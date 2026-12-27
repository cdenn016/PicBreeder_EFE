"""Phase 1 (Track 1): Weight-Space FER-Teacher -> UFR-Student Multi-Seed Runner & Report Generator.

Executes the full Table 1 / Hypothesis H4 benchmark from ``00_MASTER_RESEARCH_PLAN.md``:
1. Offline frozen teacher extraction (N=4,096 real multi-domain texts, M=64 curated SAE fields,
   r=6 unsupervised early-layer coordinates):
   - Primary Teacher: ``google/gemma-3-1b-pt`` (L17) + ``google/gemma-scope-2-1b-pt`` (16k JumpReLU,
     ``apply_b_dec_to_input=False``)
   - Cross-Check Teacher: ``google/gemma-2-2b`` (L20) +
     ``chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40`` (32k, ``apply_b_dec_to_input=True``)
2. 3-Arm Exact-Parity Goal-Free Evolution on the configured seeds
   (``cascading_efe`` vs. ``flat_efe`` vs. ``fixed_goal`` at exact matched eval budget ``12,480``).
3. Lossless ``LayerizedDAG`` Ports per teacher (Top-2/seed x 3 arms, 30 for 5 seeds; strict
   ``max|Delta| <= 1e-5``) + Behavioral-Parity Dense SGD & ReLU Twins + All 4 Kumar/Lehman metrics:
   - Deduplicated Novel Internal Maps (``|rho| <= 0.98``)
   - Orthonormal PCA Factorization / Symmetry Energy ``L_G^{PCA}``
   - Active Paired Column-Sweep Smoothness, Jitter & Validity-Conditioned ``Fact(r)`` (Eq. M9)
   - 4-Way Adam & Vanilla-SGD ``UFR+X`` Compatible vs. Incompatible Forgetting Double-Dissociation
4. Controlled Algorithmic Companion (``Z_17 x Z_17`` modular torus, same seeds, exact ``G_algo``).
5. Exact statistics over the ``n`` seeds (``ddof=1`` SD, raw-float ratios, ``k/n`` wins, ``2^n`` sign-flip p,
   paired-t 95% intervals), publication figures (``track1_ufr_showdown.png`` &
   ``track1_forgetting_flip.png``), ``summary.json``, ``summary.csv``, and
   ``PHASE1_TRACK1_REPORT.md`` with strictly repo-relative POSIX paths (zero privacy leaks!).

Verdict: the printed and reported H4 status comes from the registered H4 row (plan line 320), scored
per teacher by :func:`llm_efe_picbreeder.diagnostics.h4_gates.score_h4_gates` and stored as
``h4_registered_gates``. It is NO-GO whenever a registered refutation clause fires for an LLM+SAE
teacher, GO only when every confirmation clause passes, PARTIAL otherwise. The gates read the stage 2
per-seed values, in which the novel-map fraction, the Adam compatible and incompatible forgetting
(sparse DAG, dense SGD twin, dense UFR+X) and the in-mask adaptation ratios are parity-filtered
(a port enters only when both its SGD and ReLU twins reach ``R^2 >= 0.99`` and PSNR ``>= 38 dB``),
while PCA symmetry energy, ``Fact(r)`` and active sweep jitter use every port. The older per-teacher
``gates`` block is kept and reported as legacy gates.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.provenance import build_provenance
from llm_efe_picbreeder.diagnostics.layerize_dag import (
    LayerizedDAG,
    train_dense_sgd_twin,
    train_relu_sgd_twin,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    analyze_hidden_maps_and_pca,
    paired_seed_stats,
    run_active_column_sweeps,
    run_track1_adaptation_sweep,
    run_ufr_x_forgetting_suite,
    sample_layer_column_specs,
)
from llm_efe_picbreeder.diagnostics.stage2_controls import (
    PARITY_PSNR_MIN_DB,
    PARITY_R2_MIN,
    build_control_comparison_block,
    common_adaptation_level,
    finite_mean,
    matched_adaptation_comparison,
    port_parity_record,
    render_control_comparison_markdown,
    render_matched_adaptation_markdown,
    summarize_port_parity,
)
from llm_efe_picbreeder.diagnostics.h4_gates import combine_h4_verdicts, required_wins, score_h4_gates
from llm_efe_picbreeder.substrates.track1_circuit.algo_symbol_circuit import (
    AlgoSymmetryPermutations,
    build_algo_symbol_dataset,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TeacherConceptDataset,
    Track1CircuitEvaluator,
    Track1EvolutionConfig,
    Track1FieldScorer,
    extract_teacher_corpus_dataset,
    load_multidomain_corpus,
    make_synthetic_teacher_dataset,
    run_track1_evolution,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import (
    load_chanind_matryoshka_sae,
    load_gemma_scope2_sae,
    load_jbloom_gpt2_sae,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG_PATH = PKG_ROOT / "configs" / "tier1_gemma3_1b_track1.yaml"
DEFAULT_OUT_DIR = PKG_ROOT / "outputs" / "paper2" / "phase1_track1"


def _repo_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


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


def _audit_single_elite(
    genome: Any,
    concept_label: str,
    dataset: TeacherConceptDataset,
    evaluator: Track1CircuitEvaluator,
    scorer: Track1FieldScorer,
    *,
    symmetry_perms: Sequence[torch.Tensor] | None,
    audit_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Port one elite to lossless LayerizedDAG, train parity twins, and run all 4 UFR audits."""
    c_idx = (
        dataset.concept_labels.index(concept_label)
        if concept_label in dataset.concept_labels
        else 0
    )
    atol = float(audit_cfg.get("layerize_atol", 1e-5))
    lay_efe = LayerizedDAG(
        genome,
        num_inputs=dataset.num_inputs,
        num_outputs=1,
        output_mode="sigmoid",
        device="cpu",
    )
    max_diff = lay_efe.verify_equivalence(
        genome, evaluator, dataset.coords, atol=atol, strict=True
    )

    # Train behavioral-parity Dense SGD Twin & Dense ReLU Twin
    sgd_twin, sgd_info = train_dense_sgd_twin(
        genome,
        evaluator,
        dataset.coords,
        steps=int(audit_cfg.get("twin_steps", 2500)),
        lr=float(audit_cfg.get("twin_lr", 8e-3)),
        seed=seed,
        target_psnr=float(audit_cfg.get("twin_target_psnr", 38.5)),
        target_r2=float(audit_cfg.get("twin_target_r2", 0.992)),
        max_restarts=int(audit_cfg.get("twin_max_restarts", 4)),
        polish_steps=int(audit_cfg.get("twin_polish_steps", 1200)),
    )
    relu_twin, relu_info = train_relu_sgd_twin(
        genome,
        evaluator,
        dataset.coords,
        layer_widths=lay_efe.layer_widths,
        steps=int(audit_cfg.get("twin_steps", 2500)),
        lr=float(audit_cfg.get("twin_lr", 8e-3)),
        seed=seed + 17,
        target_psnr=float(audit_cfg.get("twin_target_psnr", 38.5)),
        target_r2=float(audit_cfg.get("twin_target_r2", 0.992)),
        max_restarts=int(audit_cfg.get("twin_max_restarts", 4)),
        polish_steps=int(audit_cfg.get("twin_polish_steps", 1200)),
    )

    # Criterion 2: Novel Internal Maps (|rho|<=0.98) & Orthonormal PCA Symmetry Energy. Without the key the
    # symmetry energies of raw units and outputs are not centered, as in the stored runs; no report prints them.
    center_even_part = bool(audit_cfg.get("center_symmetry_even_part", False))
    # Without the key a network without an active hidden unit or an active sweep scores 0.0 on symmetry energy and
    # jitter, as in the stored runs; with it these values are undefined and drop out of the means.
    undefined_as_nan = bool(audit_cfg.get("undefined_as_nan", False))
    maps_efe = analyze_hidden_maps_and_pca(
        lay_efe,
        dataset.coords,
        concept_fields=dataset.concept_fields,
        symmetry_flip_axes=dataset.symmetry_flip_axes,
        symmetry_perms=symmetry_perms,
        center_even_part=center_even_part,
        undefined_as_nan=undefined_as_nan,
    )
    maps_sgd = analyze_hidden_maps_and_pca(
        sgd_twin,
        dataset.coords,
        concept_fields=dataset.concept_fields,
        symmetry_flip_axes=dataset.symmetry_flip_axes,
        symmetry_perms=symmetry_perms,
        center_even_part=center_even_part,
        undefined_as_nan=undefined_as_nan,
    )
    maps_relu = analyze_hidden_maps_and_pca(
        relu_twin,
        dataset.coords,
        concept_fields=dataset.concept_fields,
        symmetry_flip_axes=dataset.symmetry_flip_axes,
        symmetry_perms=symmetry_perms,
        center_even_part=center_even_part,
        undefined_as_nan=undefined_as_nan,
    )

    # Criterion 3: Paired Active Column Sweeps & Validity-Conditioned Fact(r) (Eq. M9)
    specs = sample_layer_column_specs(
        lay_efe.layer_widths,
        num_sweeps=int(audit_cfg.get("sweep_num_sweeps", 16)),
        seed=seed + 29,
    )
    sw_efe = run_active_column_sweeps(
        lay_efe,
        dataset,
        scorer=scorer,
        specs=specs,
        delta_radius=float(audit_cfg.get("sweep_delta_radius", 1.5)),
        num_steps=int(audit_cfg.get("sweep_num_steps", 17)),
        undefined_as_nan=undefined_as_nan,
    )
    sw_sgd = run_active_column_sweeps(
        sgd_twin,
        dataset,
        scorer=scorer,
        specs=specs,
        delta_radius=float(audit_cfg.get("sweep_delta_radius", 1.5)),
        num_steps=int(audit_cfg.get("sweep_num_steps", 17)),
        undefined_as_nan=undefined_as_nan,
    )
    sw_relu = run_active_column_sweeps(
        relu_twin,
        dataset,
        scorer=scorer,
        specs=specs,
        delta_radius=float(audit_cfg.get("sweep_delta_radius", 1.5)),
        num_steps=int(audit_cfg.get("sweep_num_steps", 17)),
        undefined_as_nan=undefined_as_nan,
    )

    # Criterion 4: 4-Way Adam & Vanilla-SGD UFR+X Compatible vs Incompatible Double-Dissociation
    fg = run_ufr_x_forgetting_suite(
        genome,
        lay_efe,
        sgd_twin,
        relu_twin,
        dataset,
        target_concept_idx=c_idx,
        scorer=scorer,
        steps=int(audit_cfg.get("forgetting_steps", 120)),
        lr_adam=float(audit_cfg.get("forgetting_lr_adam", 5e-3)),
        lr_sgd=float(audit_cfg.get("forgetting_lr_sgd", 8e-2)),
    )

    # Stage 2 control 1: per-port twin parity (both R^2 and PSNR thresholds, per twin).
    par_cfg = dict(audit_cfg.get("parity_exclusion", {}) or {})
    parity = port_parity_record(
        {"sgd": sgd_info, "relu": relu_info},
        r2_min=float(par_cfg.get("r2_min", PARITY_R2_MIN)),
        psnr_min=float(par_cfg.get("psnr_min", PARITY_PSNR_MIN_DB)),
        required_twins=list(par_cfg.get("required_twins", ["sgd", "relu"])),
    )

    # Stage 2 control 2: learning-rate x step-count sweep for matched-adaptation forgetting (opt-in).
    ma_cfg = dict(audit_cfg.get("matched_adaptation", {}) or {})
    adaptation_sweep: dict[str, Any] | None = None
    if bool(ma_cfg.get("enabled", False)):
        adaptation_sweep = run_track1_adaptation_sweep(
            genome,
            lay_efe,
            sgd_twin,
            relu_twin,
            dataset,
            target_concept_idx=c_idx,
            lrs_adam=[float(x) for x in ma_cfg["lrs_adam"]],
            lrs_sgd=[float(x) for x in ma_cfg["lrs_sgd"]],
            step_grid=[int(x) for x in ma_cfg["steps"]],
            edit_kinds=[str(x) for x in ma_cfg.get("edit_kinds", ["compat_concept"])],
        )

    return {
        "concept_label": concept_label,
        "concept_idx": int(c_idx),
        "genome_nodes": int(genome.num_nodes),
        "genome_enabled_conns": int(genome.num_enabled_conns),
        "layer_widths": list(lay_efe.layer_widths),
        "off_support_fraction": float(lay_efe.off_support_fraction),
        "layerize_max_diff": float(max_diff),
        "sgd_twin_parity": sgd_info,
        "relu_twin_parity": relu_info,
        "maps_efe": maps_efe.to_dict(),
        "maps_sgd": maps_sgd.to_dict(),
        "maps_relu": maps_relu.to_dict(),
        "sweeps_efe": sw_efe.to_dict(),
        "sweeps_sgd": sw_sgd.to_dict(),
        "sweeps_relu": sw_relu.to_dict(),
        "forgetting": fg.to_dict(),
        "port_parity": parity,
        "adaptation_sweep": adaptation_sweep,
    }

TRACK1_ARMS: tuple[str, ...] = ("cascading_efe", "flat_efe", "fixed_goal")
TRACK1_TWINS: tuple[str, ...] = ("sgd_twin", "relu_twin")
_TWIN_MAPS = {"sgd_twin": "maps_sgd", "relu_twin": "maps_relu"}
_TWIN_SWEEPS = {"sgd_twin": "sweeps_sgd", "relu_twin": "sweeps_relu"}
_TWIN_FG_MODEL = {"sgd_twin": "dense_sgd_twin", "relu_twin": "dense_relu_twin"}


def _stage2_metric_specs() -> list[tuple[str, bool, bool, Any]]:
    """``(metric, higher_is_better, parity_filtered, getter(elite_audit, label_kind) -> value or None)``.

    ``label_kind`` is ``"evolved"`` for the arm's own evolved circuit or a twin name. Novel-map and
    forgetting metrics are parity-filtered; PCA symmetry and the sweep metrics use every port.
    """
    specs: list[tuple[str, bool, bool, Any]] = [
        (
            "novel_map_fraction",
            False,
            True,
            lambda a, k: a["maps_efe" if k == "evolved" else _TWIN_MAPS[k]]["novel_map_fraction"],
        ),
        (
            "pca_active_sym_energy",
            False,
            False,
            lambda a, k: a["maps_efe" if k == "evolved" else _TWIN_MAPS[k]]["pca_active_sym_energy"],
        ),
        ("active_fact_r", True, False, lambda a, k: a["sweeps_efe" if k == "evolved" else _TWIN_SWEEPS[k]]["active_fact_r"]),
        (
            "active_mid_sweep_jitter",
            False,
            False,
            lambda a, k: a["sweeps_efe" if k == "evolved" else _TWIN_SWEEPS[k]].get("active_mid_sweep_jitter"),
        ),
        (
            "valid_fact_fraction",
            True,
            False,
            lambda a, k: a["sweeps_efe" if k == "evolved" else _TWIN_SWEEPS[k]]["valid_fact_fraction"],
        ),
    ]
    for edit in ("compat_concept", "incompat_xor"):
        for opt in ("adam", "sgd"):
            specs.append(
                (
                    f"forgetting_{edit}_{opt}",
                    False,
                    True,
                    lambda a, k, e=edit, o=opt: a["forgetting"]["results"][
                        f"{e}_{o}_{'sparse_dag' if k == 'evolved' else _TWIN_FG_MODEL[k]}"
                    ]["held_out_mse"],
                )
            )
            specs.append(
                (
                    f"forgetting_{edit}_{opt}_dense_ufr_x",
                    False,
                    True,
                    lambda a, k, e=edit, o=opt: (
                        a["forgetting"]["results"][f"{e}_{o}_dense_ufr_x"]["held_out_mse"] if k == "evolved" else None
                    ),
                )
            )
            specs.append(
                (
                    f"adapt_ratio_{edit}_{opt}",
                    False,
                    True,
                    lambda a, k, e=edit, o=opt: a["forgetting"]["results"][
                        f"{e}_{o}_{'sparse_dag' if k == 'evolved' else _TWIN_FG_MODEL[k]}"
                    ]["in_mask_adaptation_ratio"],
                )
            )
    return specs


MATCHED_REFERENCE = "cascading_efe/sparse_dag"
DENSE_PORT = "cascading_efe/dense_ufr_x"


def matched_adaptation_readings(
    curves: dict[str, dict[str, dict[Any, list[list[Any]]]]], seeds: Sequence[int], ma_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Forgetting at equal adaptation, read from the curves of one teacher.

    ``curves`` maps a condition (edit and optimizer) to ``arm/model -> seed -> port curves``. ``comparison`` is the
    registered reading: linear interpolation, and per seed the mean over the ports that reach the level in the
    arm concerned. Beside it stand the ports that both networks bring to the level (``vs_common_ports`` in
    the same block), the same comparison under the power-law rule (``comparison_power``), and the dense port of
    the Cascading networks under Adam against the same port under SGD (``adam_vs_sgd_dense_port``).
    """
    include_origin = bool(ma_cfg.get("include_origin", True))
    out: dict[str, Any] = {"include_origin": include_origin, "conditions": {}, "adam_vs_sgd_dense_port": {}}
    levels_cfg = [float(x) for x in ma_cfg.get("levels", [])]
    for cond, cset in curves.items():
        if MATCHED_REFERENCE not in cset:
            continue
        levels = list(levels_cfg)
        common = common_adaptation_level(cset, fraction=float(ma_cfg.get("common_level_fraction", 0.9)))
        if math.isfinite(common) and common > 0.0:
            levels.append(common)
        controls = sorted(k for k in cset if k != MATCHED_REFERENCE)
        kwargs: dict[str, Any] = {
            "reference": MATCHED_REFERENCE,
            "controls": controls,
            "levels": levels,
            "seeds": seeds,
            "include_origin": include_origin,
            "same_port_controls": [c for c in controls if c.startswith("cascading_efe/")],
        }
        out["conditions"][cond] = {
            "common_level": common,
            "comparison": matched_adaptation_comparison(cset, **kwargs),
            "comparison_power": matched_adaptation_comparison(cset, rule="power", **kwargs),
            "curves": {lab: {str(s): ports_c for s, ports_c in by_s.items()} for lab, by_s in cset.items()},
        }
    for edit in sorted({c.rsplit("_", 1)[0] for c in curves}):
        pair = {opt: curves.get(f"{edit}_{opt}", {}).get(DENSE_PORT) for opt in ("adam", "sgd")}
        if not all(pair.values()):
            continue
        out["adam_vs_sgd_dense_port"][edit] = {
            rule: matched_adaptation_comparison(
                pair, reference="adam", controls=["sgd"], levels=levels_cfg, seeds=seeds, include_origin=include_origin,
                rule=rule, same_port_controls=["sgd"],
            )
            for rule in ("linear", "power")
        }
    return out


def render_matched_adaptation_readings(readings: dict[str, Any], teacher: str) -> list[str]:
    """Report section of :func:`matched_adaptation_readings` for one teacher."""
    lines: list[str] = []
    for cond, cd in readings["conditions"].items():
        for key, name in (("comparison", "registered reading"), ("comparison_power", "second reading, power law")):
            if key in cd:
                lines.extend(
                    render_matched_adaptation_markdown(
                        cd[key],
                        title=f"`{teacher}` `{cond}`: off-target interference at matched target adaptation, {name} (common level `{cd['common_level']:.4g}`)",
                    )
                )
    for edit, by_rule in readings.get("adam_vs_sgd_dense_port", {}).items():
        for rule, res in by_rule.items():
            lines.extend(render_matched_adaptation_markdown(res, title=f"`{teacher}` `{edit}`: dense port under Adam (reference) against SGD, {rule} rule"))
    return lines


def _build_stage2_track1(
    per_seed_records: dict[str, list[dict[str, Any]]],
    seeds: Sequence[int],
    audit_cfg: dict[str, Any],
) -> dict[str, Any]:
    r"""Stage 2 controls for one teacher: per-port parity, EFE against every control, matched adaptation.

    Seed values are means over the seed's audited ports; parity-filtered metrics average only the
    ports whose required twins meet parity (both $R^2 \ge 0.99$ and PSNR $\ge 38$ dB by default),
    and a seed with no such port is dropped from the paired test (listed in ``seeds_dropped``).
    """
    arms = [a for a in TRACK1_ARMS if a in per_seed_records]
    ports: list[dict[str, Any]] = []
    for arm in arms:
        for rec in per_seed_records[arm]:
            for e_idx, aud in enumerate(rec["elites"]):
                ports.append({"arm": arm, "seed": int(rec["seed"]), "elite_index": e_idx, **aud["port_parity"]})

    metric_values: dict[str, dict[str, list[float]]] = {}
    hib: dict[str, bool] = {}
    filtered: dict[str, bool] = {}
    for metric, higher, par_f, getter in _stage2_metric_specs():
        hib[metric] = higher
        filtered[metric] = par_f
        by_label: dict[str, list[float]] = {}
        for arm in arms:
            for kind in ("evolved", *TRACK1_TWINS):
                label = arm if kind == "evolved" else f"{arm}:{kind}"
                vals: list[float] = []
                applicable = True
                for rec in per_seed_records[arm]:
                    port_vals: list[float] = []
                    for aud in rec["elites"]:
                        if par_f and not aud["port_parity"]["port_ok"]:
                            continue
                        v = getter(aud, kind)
                        if v is None:
                            applicable = False
                            break
                        port_vals.append(float(v))
                    if not applicable:
                        break
                    vals.append(finite_mean(port_vals))
                if applicable:
                    by_label[label] = vals
        metric_values[metric] = by_label

    seed_list = [int(s) for s in seeds]
    efe_vs_controls = build_control_comparison_block(
        metric_values,
        hib,
        reference="cascading_efe",
        controls=[a for a in arms if a != "cascading_efe"] + [f"cascading_efe:{t}" for t in TRACK1_TWINS],
        seeds=seed_list,
        parity_filtered=filtered,
    )
    arm_vs_own_twins = {
        arm: build_control_comparison_block(
            metric_values,
            hib,
            reference=arm,
            controls=[f"{arm}:{t}" for t in TRACK1_TWINS],
            seeds=seed_list,
            parity_filtered=filtered,
        )
        for arm in arms
        if arm != "cascading_efe"
    }

    out: dict[str, Any] = {
        "parity_criterion": {
            "r2_min": float((audit_cfg.get("parity_exclusion") or {}).get("r2_min", PARITY_R2_MIN)),
            "psnr_min_db": float((audit_cfg.get("parity_exclusion") or {}).get("psnr_min", PARITY_PSNR_MIN_DB)),
            "required_twins": list((audit_cfg.get("parity_exclusion") or {}).get("required_twins", ["sgd", "relu"])),
            "applies_to": sorted(m for m, f in filtered.items() if f),
        },
        "port_parity": ports,
        "port_parity_summary": summarize_port_parity(ports),
        "seed_metric_values": metric_values,
        "efe_vs_controls": efe_vs_controls,
        "arm_vs_own_twins": arm_vs_own_twins,
        "matched_adaptation": None,
    }

    # Matched-adaptation forgetting (only when the sweep ran).
    ma_cfg = dict(audit_cfg.get("matched_adaptation", {}) or {})
    if bool(ma_cfg.get("enabled", False)):
        curves: dict[str, dict[str, dict[int, list[list[tuple[float, float]]]]]] = {}
        for arm in arms:
            for rec in per_seed_records[arm]:
                s = int(rec["seed"])
                for aud in rec["elites"]:
                    if not aud["port_parity"]["port_ok"] or aud.get("adaptation_sweep") is None:
                        continue
                    port_curves: dict[str, dict[str, list[tuple[float, float]]]] = {}
                    for p in aud["adaptation_sweep"]["points"]:
                        cond = f"{p['edit']}_{p['optimizer']}"
                        port_curves.setdefault(cond, {}).setdefault(f"{arm}/{p['model_kind']}", []).append(
                            (float(p["adaptation"]), float(p["interference"]))
                        )
                    for cond, by_label in port_curves.items():
                        for label, pts in by_label.items():
                            curves.setdefault(cond, {}).setdefault(label, {}).setdefault(s, []).append(pts)
        out["matched_adaptation"] = matched_adaptation_readings(curves, seed_list, ma_cfg)
    return out


def run_benchmark_for_dataset(
    dataset: TeacherConceptDataset,
    *,
    seeds: Sequence[int],
    evo_cfg: Track1EvolutionConfig,
    audit_cfg: dict[str, Any],
    top_k_elites: int = 2,
    symmetry_perms: Sequence[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run the complete 3-arm Track-1 benchmark and the UFR audit of every port on ``dataset`` for all ``seeds``."""
    t_start = time.perf_counter()
    evaluator = Track1CircuitEvaluator(
        num_inputs=dataset.num_inputs, num_outputs=1, output_mode="sigmoid", device="cpu"
    )
    scorer = Track1FieldScorer(dataset, device="cpu")
    n_boot = int(audit_cfg.get("bootstrap_resamples", 10_000))
    drop_undefined = bool(audit_cfg.get("undefined_as_nan", False))
    # True takes the novel-map share of the evolved circuits, and with it the gate, over the structural units alone;
    # the pass-through copies of a layerized circuit add nothing to the count but stand in the stored denominator.
    novel_key = (
        "novel_map_fraction_no_pass_through"
        if bool(audit_cfg.get("gate_novel_maps_without_pass_through", False))
        else "novel_map_fraction"
    )

    def _defined_mean_sd(vals: Sequence[float]) -> tuple[float, float]:
        return _sample_mean_sd([v for v in vals if math.isfinite(v)] if drop_undefined else vals)

    print(
        f"\n================ [{dataset.teacher_name}] {len(seeds)}-Seed Track-1 Benchmark "
        f"(N={dataset.num_points}, M={dataset.num_concepts}, budget={evo_cfg.total_eval_budget}) ================"
    )

    per_seed_records: dict[str, list[dict[str, Any]]] = {
        "cascading_efe": [],
        "flat_efe": [],
        "fixed_goal": [],
    }
    all_max_diffs: list[float] = []
    all_sgd_r2s: list[float] = []
    all_sgd_psnrs: list[float] = []
    all_relu_r2s: list[float] = []
    all_relu_psnrs: list[float] = []

    for seed in seeds:
        t_seed = time.perf_counter()
        # 1. Cascading EFE
        res_casc = run_track1_evolution(
            dataset, arm="cascading_efe", seed=int(seed), config=evo_cfg, top_k_elites=top_k_elites
        )
        assert res_casc.total_evals == evo_cfg.total_eval_budget, (
            f"Cascading eval parity mismatch: {res_casc.total_evals} != {evo_cfg.total_eval_budget}"
        )

        # 2. Flat Branching EFE (exact matched budget)
        res_flat = run_track1_evolution(
            dataset, arm="flat_efe", seed=int(seed), config=evo_cfg, top_k_elites=top_k_elites
        )
        assert res_flat.total_evals == evo_cfg.total_eval_budget, (
            f"Flat eval parity mismatch: {res_flat.total_evals} != {evo_cfg.total_eval_budget}"
        )

        # 3. Fixed-Goal Direct Evolution targeting Cascading's exact Top-K discovered concepts!
        tgt_indices: list[int] = []
        for entry in res_casc.top_elites[:top_k_elites]:
            if entry.concept_label in dataset.concept_labels:
                c_i = dataset.concept_labels.index(entry.concept_label)
                if c_i not in tgt_indices:
                    tgt_indices.append(c_i)
        while len(tgt_indices) < top_k_elites:
            for cand in range(dataset.num_concepts):
                if cand not in tgt_indices:
                    tgt_indices.append(cand)
                    break

        res_fg = run_track1_evolution(
            dataset,
            arm="fixed_goal",
            seed=int(seed),
            config=evo_cfg,
            target_concept_indices=tgt_indices,
            top_k_elites=top_k_elites,
        )
        assert res_fg.total_evals == evo_cfg.total_eval_budget, (
            f"Fixed-Goal eval parity mismatch: {res_fg.total_evals} != {evo_cfg.total_eval_budget}"
        )

        # Audit Top-2 elites per arm (6 audits/seed -> 30 lossless LayerizedDAG ports over 5 seeds!)
        for arm_name, arm_res in (
            ("cascading_efe", res_casc),
            ("flat_efe", res_flat),
            ("fixed_goal", res_fg),
        ):
            elite_audits: list[dict[str, Any]] = []
            for e_idx, entry in enumerate(arm_res.top_elites[:top_k_elites]):
                aud = _audit_single_elite(
                    entry.genome,
                    entry.concept_label,
                    dataset,
                    evaluator,
                    scorer,
                    symmetry_perms=symmetry_perms,
                    audit_cfg=audit_cfg,
                    seed=int(seed) * 100 + e_idx * 13 + (0 if arm_name == "cascading_efe" else (37 if arm_name == "flat_efe" else 71)),
                )
                all_max_diffs.append(aud["layerize_max_diff"])
                all_sgd_r2s.append(aud["sgd_twin_parity"]["r2"])
                all_sgd_psnrs.append(aud["sgd_twin_parity"]["psnr"])
                all_relu_r2s.append(aud["relu_twin_parity"]["r2"])
                all_relu_psnrs.append(aud["relu_twin_parity"]["psnr"])
                elite_audits.append(aud)

            # Aggregate seed-level averages across Top-2 elites (independent n=5 matched seeds!)
            def _mean_path(fn: Any) -> float:
                vals = [float(fn(a)) for a in elite_audits]
                if drop_undefined:
                    return finite_mean(vals)
                return float(sum(vals) / max(1, len(vals)))

            seed_agg = {
                "seed": int(seed),
                "evolution": arm_res.to_summary_dict(),
                "num_elites_audited": len(elite_audits),
                "max_layerize_diff": max(a["layerize_max_diff"] for a in elite_audits),
                "sgd_r2": _mean_path(lambda a: a["sgd_twin_parity"]["r2"]),
                "sgd_psnr": _mean_path(lambda a: a["sgd_twin_parity"]["psnr"]),
                "relu_r2": _mean_path(lambda a: a["relu_twin_parity"]["r2"]),
                "relu_psnr": _mean_path(lambda a: a["relu_twin_parity"]["psnr"]),
                "off_support_fraction": _mean_path(lambda a: a["off_support_fraction"]),
                # Criterion 2: Novel maps & PCA L_G^PCA
                "efe_novel_frac": _mean_path(lambda a: a["maps_efe"][novel_key]),
                "efe_novel_frac_no_pass_through": _mean_path(
                    lambda a: a["maps_efe"].get("novel_map_fraction_no_pass_through", float("nan"))
                ),
                "sgd_novel_frac": _mean_path(lambda a: a["maps_sgd"]["novel_map_fraction"]),
                "relu_novel_frac": _mean_path(lambda a: a["maps_relu"]["novel_map_fraction"]),
                "efe_novel_count": _mean_path(lambda a: a["maps_efe"]["num_novel_maps"]),
                "sgd_novel_count": _mean_path(lambda a: a["maps_sgd"]["num_novel_maps"]),
                "efe_pca_sym": _mean_path(lambda a: a["maps_efe"]["pca_active_sym_energy"]),
                "sgd_pca_sym": _mean_path(lambda a: a["maps_sgd"]["pca_active_sym_energy"]),
                "relu_pca_sym": _mean_path(lambda a: a["maps_relu"]["pca_active_sym_energy"]),
                "efe_pca_purity": _mean_path(lambda a: a["maps_efe"]["pca_concept_purity"]),
                "sgd_pca_purity": _mean_path(lambda a: a["maps_sgd"]["pca_concept_purity"]),
                # Criterion 3: Active Column Sweeps & Fact(r)
                "efe_fact_r": _mean_path(lambda a: a["sweeps_efe"]["active_fact_r"]),
                "sgd_fact_r": _mean_path(lambda a: a["sweeps_sgd"]["active_fact_r"]),
                "relu_fact_r": _mean_path(lambda a: a["sweeps_relu"]["active_fact_r"]),
                "efe_sweep_jitter": _mean_path(lambda a: a["sweeps_efe"]["active_mid_sweep_jitter"]),
                "sgd_sweep_jitter": _mean_path(lambda a: a["sweeps_sgd"]["active_mid_sweep_jitter"]),
                "relu_sweep_jitter": _mean_path(lambda a: a["sweeps_relu"]["active_mid_sweep_jitter"]),
                "efe_sweep_curv": _mean_path(lambda a: a["sweeps_efe"]["active_local_curvature"]),
                "sgd_sweep_curv": _mean_path(lambda a: a["sweeps_sgd"]["active_local_curvature"]),
                "efe_sweep_str": _mean_path(lambda a: a["sweeps_efe"]["active_path_straightness"]),
                "sgd_sweep_str": _mean_path(lambda a: a["sweeps_sgd"]["active_path_straightness"]),
                # Criterion 4: 4-Way Adam & SGD UFR+X Compatible vs Incompatible Forgetting
                "compat_adam_sparse_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_sparse_dag"]["held_out_mse"]),
                "compat_adam_ufrx_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_ufr_x"]["held_out_mse"]),
                "compat_adam_sgdtwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_sgd_twin"]["held_out_mse"]),
                "compat_adam_relutwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_relu_twin"]["held_out_mse"]),
                "compat_sgd_sparse_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_sgd_sparse_dag"]["held_out_mse"]),
                "compat_sgd_ufrx_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_sgd_dense_ufr_x"]["held_out_mse"]),
                "compat_sgd_sgdtwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_sgd_dense_sgd_twin"]["held_out_mse"]),
                "compat_sgd_relutwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_sgd_dense_relu_twin"]["held_out_mse"]),
                "incompat_adam_sparse_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_adam_sparse_dag"]["held_out_mse"]),
                "incompat_adam_ufrx_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_adam_dense_ufr_x"]["held_out_mse"]),
                "incompat_adam_sgdtwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_adam_dense_sgd_twin"]["held_out_mse"]),
                "incompat_adam_relutwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_adam_dense_relu_twin"]["held_out_mse"]),
                "incompat_sgd_sparse_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_sgd_sparse_dag"]["held_out_mse"]),
                "incompat_sgd_ufrx_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_sgd_dense_ufr_x"]["held_out_mse"]),
                "incompat_sgd_sgdtwin_mse": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_sgd_dense_sgd_twin"]["held_out_mse"]),
                # Held-out adaptation ratios & unrelated SAE drift & Prop. 6 awakening
                "compat_adam_sparse_adapt": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_sparse_dag"]["in_mask_adaptation_ratio"]),
                "compat_adam_ufrx_adapt": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_ufr_x"]["in_mask_adaptation_ratio"]),
                "compat_adam_sgdtwin_adapt": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_sgd_twin"]["in_mask_adaptation_ratio"]),
                "incompat_adam_sparse_adapt": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_adam_sparse_dag"]["in_mask_adaptation_ratio"]),
                "incompat_adam_sgdtwin_adapt": _mean_path(lambda a: a["forgetting"]["results"]["incompat_xor_adam_dense_sgd_twin"]["in_mask_adaptation_ratio"]),
                "compat_adam_sparse_saedrift": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_sparse_dag"]["unrelated_sae_drift"]),
                "compat_adam_sgdtwin_saedrift": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_sgd_twin"]["unrelated_sae_drift"]),
                "compat_adam_ufrx_saedrift": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_ufr_x"]["unrelated_sae_drift"]),
                "prop6_adam_step1_awaken": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_ufr_x"]["step1_wL_awaken_frac"]),
                "prop6_sgd_step1_awaken": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_sgd_dense_ufr_x"]["step1_wL_awaken_frac"]),
                "prop6_adam_step2_awaken": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_adam_dense_ufr_x"]["step2_wprev_awaken_frac"]),
                "prop6_sgd_step2_awaken": _mean_path(lambda a: a["forgetting"]["results"]["compat_concept_sgd_dense_ufr_x"]["step2_wprev_awaken_frac"]),
                "elites": elite_audits,
            }
            per_seed_records[arm_name].append(seed_agg)

        c_rec = per_seed_records["cascading_efe"][-1]
        print(
            f"  [seed={seed}] {time.perf_counter()-t_seed:.1f}s | "
            f"Casc niches={res_casc.num_niches} max_u_det={res_casc.max_u_detail_eot:.3f} bursts={res_casc.num_bursts} | "
            f"Flat niches={res_flat.num_niches} max_u_det={res_flat.max_u_detail_eot:.3f} | "
            f"novel(EFE/SGD)={c_rec['efe_novel_frac']:.3f}/{c_rec['sgd_novel_frac']:.3f} | "
            f"PCA_LG(EFE/SGD)={c_rec['efe_pca_sym']:.3f}/{c_rec['sgd_pca_sym']:.3f} | "
            f"Fact(EFE/SGD)={c_rec['efe_fact_r']:.3f}/{c_rec['sgd_fact_r']:.3f} | "
            f"CompatAdam(Sp/UFRX/SGD)={c_rec['compat_adam_sparse_mse']:.4f}/{c_rec['compat_adam_ufrx_mse']:.4f}/{c_rec['compat_adam_sgdtwin_mse']:.4f}"
        )

    # Compute exact paired statistical comparisons (n = len(seeds))
    casc = per_seed_records["cascading_efe"]
    flat = per_seed_records["flat_efe"]
    fg_arm = per_seed_records["fixed_goal"]

    def _col(recs: list[dict[str, Any]], key: str) -> list[float]:
        return [float(r[key]) for r in recs]

    def _evo_col(recs: list[dict[str, Any]], key: str) -> list[float]:
        # Runs stored before a quantity was recorded lack it; it is then undefined and not zero.
        return [float(r["evolution"].get(key, math.nan)) for r in recs]

    stats: dict[str, Any] = {
        # Primary H4 comparisons on Cascading EFE elites vs behavioral-parity Dense SGD & ReLU twins
        "casc_efe_vs_sgd_novel_frac": paired_seed_stats(
            _col(casc, "efe_novel_frac"), _col(casc, "sgd_novel_frac"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_relu_novel_frac": paired_seed_stats(
            _col(casc, "efe_novel_frac"), _col(casc, "relu_novel_frac"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_sgd_pca_sym": paired_seed_stats(
            _col(casc, "efe_pca_sym"), _col(casc, "sgd_pca_sym"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_relu_pca_sym": paired_seed_stats(
            _col(casc, "efe_pca_sym"), _col(casc, "relu_pca_sym"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_sgd_fact_r": paired_seed_stats(
            _col(casc, "efe_fact_r"), _col(casc, "sgd_fact_r"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_relu_fact_r": paired_seed_stats(
            _col(casc, "efe_fact_r"), _col(casc, "relu_fact_r"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_sgd_jitter": paired_seed_stats(
            _col(casc, "efe_sweep_jitter"), _col(casc, "sgd_sweep_jitter"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_efe_vs_sgd_curvature": paired_seed_stats(
            _col(casc, "efe_sweep_curv"), _col(casc, "sgd_sweep_curv"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        # Criterion 4: 4-way Adam & SGD UFR+X Compatible vs Incompatible Double-Dissociation
        "compat_adam_sparse_vs_sgdtwin": paired_seed_stats(
            _col(casc, "compat_adam_sparse_mse"), _col(casc, "compat_adam_sgdtwin_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "compat_adam_sparse_vs_ufrx": paired_seed_stats(
            _col(casc, "compat_adam_sparse_mse"), _col(casc, "compat_adam_ufrx_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "compat_adam_sparse_vs_relutwin": paired_seed_stats(
            _col(casc, "compat_adam_sparse_mse"), _col(casc, "compat_adam_relutwin_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "compat_sgd_ufrx_vs_sgdtwin": paired_seed_stats(
            _col(casc, "compat_sgd_ufrx_mse"), _col(casc, "compat_sgd_sgdtwin_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "compat_sgd_sparse_vs_sgdtwin": paired_seed_stats(
            _col(casc, "compat_sgd_sparse_mse"), _col(casc, "compat_sgd_sgdtwin_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "compat_ufrx_sgd_vs_adam": paired_seed_stats(
            _col(casc, "compat_sgd_ufrx_mse"), _col(casc, "compat_adam_ufrx_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "incompat_adam_sparse_vs_sgdtwin": paired_seed_stats(
            _col(casc, "incompat_adam_sparse_mse"), _col(casc, "incompat_adam_sgdtwin_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "incompat_adam_sparse_vs_ufrx": paired_seed_stats(
            _col(casc, "incompat_adam_sparse_mse"), _col(casc, "incompat_adam_ufrx_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "compat_adam_sparse_vs_sgdtwin_saedrift": paired_seed_stats(
            _col(casc, "compat_adam_sparse_saedrift"), _col(casc, "compat_adam_sgdtwin_saedrift"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        # Arm-vs-Arm Comparisons: Cascading EFE vs Flat Branching vs Fixed-Goal Direct
        "casc_vs_flat_max_u_detail": paired_seed_stats(
            _evo_col(casc, "max_u_detail_eot"), _evo_col(flat, "max_u_detail_eot"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_flat_top8_u_detail": paired_seed_stats(
            _evo_col(casc, "top8_mean_u_detail_eot"), _evo_col(flat, "top8_mean_u_detail_eot"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_flat_num_niches": paired_seed_stats(
            _evo_col(casc, "num_niches"), _evo_col(flat, "num_niches"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_fixedgoal_novel_frac": paired_seed_stats(
            _col(casc, "efe_novel_frac"), _col(fg_arm, "efe_novel_frac"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_fixedgoal_pca_sym": paired_seed_stats(
            _col(casc, "efe_pca_sym"), _col(fg_arm, "efe_pca_sym"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_fixedgoal_fact_r": paired_seed_stats(
            _col(casc, "efe_fact_r"), _col(fg_arm, "efe_fact_r"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_fixedgoal_compat_adam_sparse": paired_seed_stats(
            _col(casc, "compat_adam_sparse_mse"), _col(fg_arm, "compat_adam_sparse_mse"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "casc_vs_fixedgoal_max_u_detail": paired_seed_stats(
            _evo_col(casc, "max_u_detail_eot"), _evo_col(fg_arm, "max_u_detail_eot"), higher_is_better=True, n_bootstrap=n_boot
        ).to_dict(),
        # Fixed-Goal's own UFR vs its SGD twin (for complete Table 1 transparency!)
        "fixedgoal_vs_sgd_novel_frac": paired_seed_stats(
            _col(fg_arm, "efe_novel_frac"), _col(fg_arm, "sgd_novel_frac"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "fixedgoal_vs_sgd_pca_sym": paired_seed_stats(
            _col(fg_arm, "efe_pca_sym"), _col(fg_arm, "sgd_pca_sym"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "flat_vs_sgd_novel_frac": paired_seed_stats(
            _col(flat, "efe_novel_frac"), _col(flat, "sgd_novel_frac"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
        "flat_vs_sgd_pca_sym": paired_seed_stats(
            _col(flat, "efe_pca_sym"), _col(flat, "sgd_pca_sym"), higher_is_better=False, n_bootstrap=n_boot
        ).to_dict(),
    }

    # Double-dissociation interaction check:
    # Compare Sparse-DAG's relative forgetting advantage (SGD_Twin / Sparse) on Compatible vs Incompatible
    # AND Sparse-DAG's in-mask adaptation failure on Incompatible XOR!
    compat_adv_ratio = stats["compat_adam_sparse_vs_sgdtwin"]["ratio_b_over_a"]
    incompat_adv_ratio = stats["incompat_adam_sparse_vs_sgdtwin"]["ratio_b_over_a"]
    compat_adapt_m, compat_adapt_sd = _sample_mean_sd(_col(casc, "compat_adam_sparse_adapt"))
    incompat_adapt_m, incompat_adapt_sd = _sample_mean_sd(_col(casc, "incompat_adam_sparse_adapt"))
    incompat_sgd_adapt_m, _ = _sample_mean_sd(_col(casc, "incompat_adam_sgdtwin_adapt"))
    # Clean dissociation holds if either (a) Sparse-DAG's MSE ratio drops sharply on incompat OR
    # (b) Sparse-DAG loses in-mask adaptability on incompat XOR (adapt_ratio jumps > 2x vs compat,
    # while dense twins still overfit incompat XOR), proving literal factor-boundary specificity!
    dissociation_ok = bool(
        (compat_adv_ratio > incompat_adv_ratio * 1.25)
        or (incompat_adapt_m > compat_adapt_m * 1.5 and incompat_adapt_m > incompat_sgd_adapt_m)
    )

    prop6_adam_s1, _ = _sample_mean_sd(_col(casc, "prop6_adam_step1_awaken"))
    prop6_sgd_s1, _ = _sample_mean_sd(_col(casc, "prop6_sgd_step1_awaken"))
    prop6_adam_s2, _ = _sample_mean_sd(_col(casc, "prop6_adam_step2_awaken"))
    prop6_sgd_s2, _ = _sample_mean_sd(_col(casc, "prop6_sgd_step2_awaken"))

    # Strict Go/No-Go gate evaluation for this teacher (00_ §5.2–5.3)
    n_seeds = len(seeds)
    win_thresh = required_wins(n_seeds)  # ceil(0.8 n): 4 of 5, 8 of 10, as the registered H4 gates
    gate_lossless = bool(max(all_max_diffs) <= float(audit_cfg.get("layerize_atol", 1e-5)))
    sgd_r2_m, sgd_r2_sd = _sample_mean_sd(all_sgd_r2s)
    sgd_psnr_m, sgd_psnr_sd = _sample_mean_sd(all_sgd_psnrs)
    relu_r2_m, relu_r2_sd = _sample_mean_sd(all_relu_r2s)
    relu_psnr_m, relu_psnr_sd = _sample_mean_sd(all_relu_psnrs)
    gate_parity = bool((sgd_r2_m >= 0.99 or sgd_psnr_m >= 38.0))
    novel_ratio = stats["casc_efe_vs_sgd_novel_frac"]["ratio_b_over_a"]  # SGD / EFE
    gate_novel = bool(novel_ratio >= 2.5 and stats["casc_efe_vs_sgd_novel_frac"]["a_wins"] >= win_thresh)
    gate_pca = bool(stats["casc_efe_vs_sgd_pca_sym"]["a_wins"] >= win_thresh)
    gate_forgetting_adam = bool(
        stats["compat_adam_sparse_vs_sgdtwin"]["a_wins"] >= win_thresh
        and stats["compat_adam_sparse_vs_ufrx"]["a_wins"] >= win_thresh
    )
    gate_dissociation = bool(dissociation_ok)

    # Also summarize arm-level evolution metrics cleanly (ddof=1)
    arm_evo_summary: dict[str, dict[str, Any]] = {}
    for arm_name, recs in per_seed_records.items():
        arm_evo_summary[arm_name] = {
            "total_evals": int(recs[0]["evolution"]["total_evals"]),
            "num_niches_mean_sd": list(_defined_mean_sd(_evo_col(recs, "num_niches"))),
            "max_u_detail_mean_sd": list(_defined_mean_sd(_evo_col(recs, "max_u_detail_eot"))),
            "top8_u_detail_mean_sd": list(_defined_mean_sd(_evo_col(recs, "top8_mean_u_detail_eot"))),
            "burst_retention_mean_sd": list(_defined_mean_sd(_evo_col(recs, "burst_retention_rate"))),
            "burst_descent_retention_mean_sd": list(_defined_mean_sd(_evo_col(recs, "burst_descent_retention_rate"))),
            "outer_cascades_mean_sd": list(_defined_mean_sd(_evo_col(recs, "outer_only_cascades"))),
            "in_burst_shifts_mean_sd": list(_defined_mean_sd(_evo_col(recs, "in_burst_shifts"))),
            "efe_novel_frac_mean_sd": list(_defined_mean_sd(_col(recs, "efe_novel_frac"))),
            "efe_novel_frac_no_pass_through_mean_sd": list(
                _defined_mean_sd([float(r.get("efe_novel_frac_no_pass_through", float("nan"))) for r in recs])
            ),
            "sgd_novel_frac_mean_sd": list(_defined_mean_sd(_col(recs, "sgd_novel_frac"))),
            "relu_novel_frac_mean_sd": list(_defined_mean_sd(_col(recs, "relu_novel_frac"))),
            "efe_pca_sym_mean_sd": list(_defined_mean_sd(_col(recs, "efe_pca_sym"))),
            "sgd_pca_sym_mean_sd": list(_defined_mean_sd(_col(recs, "sgd_pca_sym"))),
            "relu_pca_sym_mean_sd": list(_defined_mean_sd(_col(recs, "relu_pca_sym"))),
            "efe_fact_r_mean_sd": list(_defined_mean_sd(_col(recs, "efe_fact_r"))),
            "sgd_fact_r_mean_sd": list(_defined_mean_sd(_col(recs, "sgd_fact_r"))),
            "relu_fact_r_mean_sd": list(_defined_mean_sd(_col(recs, "relu_fact_r"))),
            "efe_jitter_mean_sd": list(_defined_mean_sd(_col(recs, "efe_sweep_jitter"))),
            "sgd_jitter_mean_sd": list(_defined_mean_sd(_col(recs, "sgd_sweep_jitter"))),
            "compat_adam_sparse_mean_sd": list(_defined_mean_sd(_col(recs, "compat_adam_sparse_mse"))),
            "compat_adam_ufrx_mean_sd": list(_defined_mean_sd(_col(recs, "compat_adam_ufrx_mse"))),
            "compat_adam_sgdtwin_mean_sd": list(_defined_mean_sd(_col(recs, "compat_adam_sgdtwin_mse"))),
            "compat_adam_relutwin_mean_sd": list(_defined_mean_sd(_col(recs, "compat_adam_relutwin_mse"))),
            "compat_sgd_sparse_mean_sd": list(_defined_mean_sd(_col(recs, "compat_sgd_sparse_mse"))),
            "compat_sgd_ufrx_mean_sd": list(_defined_mean_sd(_col(recs, "compat_sgd_ufrx_mse"))),
            "compat_sgd_sgdtwin_mean_sd": list(_defined_mean_sd(_col(recs, "compat_sgd_sgdtwin_mse"))),
            "incompat_adam_sparse_mean_sd": list(_defined_mean_sd(_col(recs, "incompat_adam_sparse_mse"))),
            "incompat_adam_ufrx_mean_sd": list(_defined_mean_sd(_col(recs, "incompat_adam_ufrx_mse"))),
            "incompat_adam_sgdtwin_mean_sd": list(_defined_mean_sd(_col(recs, "incompat_adam_sgdtwin_mse"))),
        }

    # Registered H4 row (plan line 320) scored as written, on the stage 2 per-seed values: novel-map,
    # forgetting and adaptation metrics parity-filtered, PCA / Fact(r) / sweep jitter over every port.
    stage2_block = _build_stage2_track1(per_seed_records, seeds, audit_cfg)
    h4_registered = score_h4_gates(
        stage2_block["seed_metric_values"],
        [int(s) for s in seeds],
        max_layerize_diff=float(max(all_max_diffs)) if all_max_diffs else None,
        layerize_atol=float(audit_cfg.get("layerize_atol", 1e-5)),
    )

    return {
        "teacher_name": dataset.teacher_name,
        "model_id": dataset.model_id,
        "sae_id": dataset.sae_id,
        "corpus_source": dataset.corpus_source,
        "dataset_metadata": dataset.metadata,
        "seeds": [int(s) for s in seeds],
        "num_ports_audited": len(all_max_diffs),
        "max_layerize_diff_all_ports": float(max(all_max_diffs)),
        "twin_parity_summary": {
            "sgd_r2_mean": sgd_r2_m,
            "sgd_r2_sd": sgd_r2_sd,
            "sgd_r2_min": float(min(all_sgd_r2s)),
            "sgd_psnr_mean": sgd_psnr_m,
            "sgd_psnr_sd": sgd_psnr_sd,
            "sgd_psnr_min": float(min(all_sgd_psnrs)),
            "relu_r2_mean": relu_r2_m,
            "relu_r2_sd": relu_r2_sd,
            "relu_psnr_mean": relu_psnr_m,
            "relu_psnr_sd": relu_psnr_sd,
        },
        "prop6_awakening_summary": {
            "adam_step1_wL_awaken_frac": prop6_adam_s1,
            "sgd_step1_wL_awaken_frac": prop6_sgd_s1,
            "adam_step2_wprev_awaken_frac": prop6_adam_s2,
            "sgd_step2_wprev_awaken_frac": prop6_sgd_s2,
        },
        "double_dissociation_summary": {
            "compat_adam_sgdtwin_over_sparse_ratio": float(compat_adv_ratio),
            "incompat_adam_sgdtwin_over_sparse_ratio": float(incompat_adv_ratio),
            "compat_adam_sparse_adapt_ratio_mean": float(compat_adapt_m),
            "compat_adam_sparse_adapt_ratio_sd": float(compat_adapt_sd),
            "incompat_adam_sparse_adapt_ratio_mean": float(incompat_adapt_m),
            "incompat_adam_sparse_adapt_ratio_sd": float(incompat_adapt_sd),
            "incompat_adam_sgdtwin_adapt_ratio_mean": float(incompat_sgd_adapt_m),
            "dissociation_verified": gate_dissociation,
        },
        "gates": {
            "lossless_ports_le_1e5": gate_lossless,
            "dense_sgd_twin_parity": gate_parity,
            "novel_maps_ge_2_5x_and_4of5": gate_novel,
            "pca_lg_beats_sgd_4of5": gate_pca,
            "adam_ufrx_forgetting_beats_both_4of5": gate_forgetting_adam,
            "incompatible_control_dissociation": gate_dissociation,
            "all_core_h4_gates_pass": bool(
                gate_lossless
                and gate_parity
                and gate_novel
                and gate_pca
                and gate_forgetting_adam
                and gate_dissociation
            ),
        },
        "arm_summary": arm_evo_summary,
        "paired_stats": stats,
        "stage2_controls": stage2_block,
        "h4_registered_gates": h4_registered,
        "wall_time_s": round(time.perf_counter() - t_start, 2),
        # Keep compact per-seed summary (drop giant nested elite dicts from top-level summary if needed,
        # or keep clean scalar seed summaries so summary.json stays readable & <250 KB!)
        "per_seed": {
            arm_name: [{k: v for k, v in rec.items() if k != "elites"} for rec in recs]
            for arm_name, recs in per_seed_records.items()
        },
    }


# ---------------------------------------------------------------------------
# Publication-Grade Figures (300 DPI, Okabe-Ito Palette, Zero Overlap)
# ---------------------------------------------------------------------------


def _plot_figures(results: dict[str, dict[str, Any]], fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Colorblind-safe Okabe-Ito palette
    c_efe = "#0072B2"  # Blue: Sparse/Layerized Cascading EFE
    c_ufrx = "#E69F00"  # Orange: Dense Layerized UFR+X
    c_sgd = "#D55E00"  # Vermilion: Dense SGD Twin (FER)
    c_relu = "#CC79A7"  # Purple: Dense ReLU Twin
    c_fg = "#009E73"  # Bluish green: Fixed-Goal Direct Evolution

    teacher_keys = list(results.keys())
    pretty_names = {
        "gemma3_1b_l17": "Gemma-3-1B\n(L17 GS2 16k)",
        "gemma2_2b_l20_matryoshka": "Gemma-2-2B\n(L20 Matryoshka 32k)",
        "algo_mod_p17": "Algo Torus\n(Z_17 x Z_17)",
        "gpt2_l8_dryrun": "GPT-2 Small\n(L8 jbloom 24k)",
        "synthetic_teacher": "Synthetic\n(Mock Teacher)",
    }
    x_labels = [pretty_names.get(k, k) for k in teacher_keys]
    x = np.arange(len(teacher_keys))

    def _pos_yerr(means: list[float], sds: list[float]) -> np.ndarray:
        lo = [min(m, s) for m, s in zip(means, sds)]
        return np.array([lo, sds], dtype=float)

    # -----------------------------------------------------------------------
    # Figure 1: Weight-Space UFR Showdown (2x2 Panels)
    # -----------------------------------------------------------------------
    fig1, axes1 = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=220)
    w = 0.19

    # Panel A: Novel Internal Maps Fraction (lower = leaner UFR)
    ax = axes1[0, 0]
    series_a = [
        ("Cascading EFE (UFR)", c_efe, "cascading_efe", "efe_novel_frac_mean_sd"),
        ("Fixed-Goal Direct", c_fg, "fixed_goal", "efe_novel_frac_mean_sd"),
        ("Dense SGD Twin (FER)", c_sgd, "cascading_efe", "sgd_novel_frac_mean_sd"),
        ("Dense ReLU Twin", c_relu, "cascading_efe", "relu_novel_frac_mean_sd"),
    ]
    max_a = 0.0
    for s_i, (lbl, col, arm_k, m_k) in enumerate(series_a):
        means = [results[t]["arm_summary"][arm_k][m_k][0] for t in teacher_keys]
        sds = [results[t]["arm_summary"][arm_k][m_k][1] for t in teacher_keys]
        max_a = max(max_a, max(m + s for m, s in zip(means, sds)))
        offs = (s_i - 1.5) * w
        ax.bar(
            x + offs, means, width=w, yerr=_pos_yerr(means, sds), capsize=3,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
    for ti, tk in enumerate(teacher_keys):
        ratio = results[tk]["paired_stats"]["casc_efe_vs_sgd_novel_frac"]["ratio_b_over_a"]
        m_efe = results[tk]["arm_summary"]["cascading_efe"]["efe_novel_frac_mean_sd"]
        ax.annotate(
            f"{ratio:.1f}x" + ("\nleaner" if ratio > 1.0 else ""),
            xy=(x[ti] - 1.5 * w, m_efe[0] + m_efe[1] + 0.03),
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=c_efe,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Novel Internal Maps Fraction (|rho| <= 0.98)")
    ax.set_title("A. Internal Functional Redundancy (Lower = Leaner UFR)")
    ax.set_ylim(0, max(1.15, max_a * 1.38))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B: Orthonormal PCA Symmetry Energy L_G^PCA (lower = cleaner factorization)
    ax = axes1[0, 1]
    series_b = [
        ("Cascading EFE (UFR)", c_efe, "cascading_efe", "efe_pca_sym_mean_sd"),
        ("Fixed-Goal Direct", c_fg, "fixed_goal", "efe_pca_sym_mean_sd"),
        ("Dense SGD Twin (FER)", c_sgd, "cascading_efe", "sgd_pca_sym_mean_sd"),
        ("Dense ReLU Twin", c_relu, "cascading_efe", "relu_pca_sym_mean_sd"),
    ]
    max_b = 0.0
    for s_i, (lbl, col, arm_k, m_k) in enumerate(series_b):
        means = [results[t]["arm_summary"][arm_k][m_k][0] for t in teacher_keys]
        sds = [results[t]["arm_summary"][arm_k][m_k][1] for t in teacher_keys]
        max_b = max(max_b, max(m + s for m, s in zip(means, sds)))
        ax.bar(
            x + (s_i - 1.5) * w, means, width=w, yerr=_pos_yerr(means, sds), capsize=3,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Orthonormal PCA Symmetry Energy L_G^PCA")
    ax.set_title("B. Basis-Invariant PCA Symmetry Energy (Lower = Better)")
    ax.set_ylim(0, max(0.5, max_b * 1.38))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel C: Active Paired Column-Sweep Fact(r) (Eq. M9, higher = cleaner monotonic axis sparsity)
    ax = axes1[1, 0]
    series_c = [
        ("Cascading EFE (UFR)", c_efe, "cascading_efe", "efe_fact_r_mean_sd"),
        ("Fixed-Goal Direct", c_fg, "fixed_goal", "efe_fact_r_mean_sd"),
        ("Dense SGD Twin (FER)", c_sgd, "cascading_efe", "sgd_fact_r_mean_sd"),
        ("Dense ReLU Twin", c_relu, "cascading_efe", "relu_fact_r_mean_sd"),
    ]
    max_c = 0.0
    for s_i, (lbl, col, arm_k, m_k) in enumerate(series_c):
        means = [results[t]["arm_summary"][arm_k][m_k][0] for t in teacher_keys]
        sds = [results[t]["arm_summary"][arm_k][m_k][1] for t in teacher_keys]
        max_c = max(max_c, max(m + s for m, s in zip(means, sds)))
        ax.bar(
            x + (s_i - 1.5) * w, means, width=w, yerr=_pos_yerr(means, sds), capsize=3,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Active Sweep Fact(r) (Eq. M9)")
    ax.set_title("C. Monotonic SAE Axis Sparsity Fact(r) (Higher = Better)")
    ax.set_ylim(0, min(1.15, max(0.35, max_c * 1.42)))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel D: Evolution Arm Showdown — Archive Max u_detail_eot
    ax = axes1[1, 1]
    w3 = 0.24
    series_d = [
        ("Cascading EFE", c_efe, "cascading_efe", "max_u_detail_mean_sd"),
        ("Flat Branching EFE", "#56B4E9", "flat_efe", "max_u_detail_mean_sd"),
        ("Fixed-Goal Direct", c_fg, "fixed_goal", "max_u_detail_mean_sd"),
    ]
    max_d = 0.0
    for s_i, (lbl, col, arm_k, m_k) in enumerate(series_d):
        means = [results[t]["arm_summary"][arm_k][m_k][0] for t in teacher_keys]
        sds = [results[t]["arm_summary"][arm_k][m_k][1] for t in teacher_keys]
        max_d = max(max_d, max(m + s for m, s in zip(means, sds)))
        ax.bar(
            x + (s_i - 1.0) * w3, means, width=w3, yerr=_pos_yerr(means, sds), capsize=3,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Archive Max u_detail_EoT (V=2, ddof=0)")
    ax.set_title("D. Exact-Budget Arm Showdown (Casc. vs. Flat vs. Direct)")
    ax.set_ylim(0, max(0.35, max_d * 1.40))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.8)

    fig1.suptitle(
        "Phase 1 (Track 1): Weight-Space FER-Teacher -> UFR-Student Showdown "
        f"({len(results[teacher_keys[0]]['seeds'])} Matched Seeds, Mean +/- Sample SD)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig1.tight_layout(rect=(0.01, 0.01, 0.99, 0.955))
    path1 = fig_dir / "track1_ufr_showdown.png"
    fig1.savefig(path1, dpi=220)
    plt.close(fig1)

    # -----------------------------------------------------------------------
    # Figure 2: 4-Way Adam & Vanilla-SGD UFR+X Continual-Edit Double-Dissociation
    # -----------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.4, 9.4), dpi=220)

    def _annotate_bars_log(ax_t: Any, bars_t: Any, vals_t: list[float]) -> None:
        for b_rect, v_val in zip(bars_t, vals_t):
            if v_val > 0:
                ax_t.annotate(
                    f"{v_val:.1e}".replace("e-0", "e-"),
                    xy=(b_rect.get_x() + b_rect.get_width() / 2.0, v_val * 1.18),
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    rotation=0,
                    color="#222222",
                )

    # Panel A: Compatible Edit under Adam (4-way, log y-axis so Gemma 1B/2B & Algo are all legible!)
    ax = axes2[0, 0]
    series_fg_a = [
        ("Sparse-DAG (UFR)", c_efe, "compat_adam_sparse_mean_sd"),
        ("Dense UFR+X (Adam)", c_ufrx, "compat_adam_ufrx_mean_sd"),
        ("Dense SGD Twin (FER)", c_sgd, "compat_adam_sgdtwin_mean_sd"),
        ("Dense ReLU Twin", c_relu, "compat_adam_relutwin_mean_sd"),
    ]
    all_a_vals: list[float] = []
    for s_i, (lbl, col, m_k) in enumerate(series_fg_a):
        means = [max(1e-6, results[t]["arm_summary"]["cascading_efe"][m_k][0]) for t in teacher_keys]
        all_a_vals.extend(means)
        bars_a = ax.bar(
            x + (s_i - 1.5) * w, means, width=w,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
        _annotate_bars_log(ax, bars_a, means)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Held-Out Forgetting MSE (~M, log scale)")
    ax.set_title("A. Compatible Localized Edit — Adam (4-Way UFR+X Flip)")
    ax.set_ylim(min(all_a_vals) * 0.45, max(all_a_vals) * 6.5)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B: Compatible Edit under Vanilla SGD (Proposition 6 Contrast, log y-axis!)
    ax = axes2[0, 1]
    series_fg_b = [
        ("Sparse-DAG (SGD)", c_efe, "compat_sgd_sparse_mean_sd"),
        ("Dense UFR+X (SGD)", c_ufrx, "compat_sgd_ufrx_mean_sd"),
        ("Dense SGD Twin (SGD)", c_sgd, "compat_sgd_sgdtwin_mean_sd"),
    ]
    all_b_vals: list[float] = []
    for s_i, (lbl, col, m_k) in enumerate(series_fg_b):
        means = [max(1e-6, results[t]["arm_summary"]["cascading_efe"][m_k][0]) for t in teacher_keys]
        all_b_vals.extend(means)
        bars_b = ax.bar(
            x + (s_i - 1.0) * w3, means, width=w3,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
        _annotate_bars_log(ax, bars_b, means)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Held-Out Forgetting MSE (~M, log scale)")
    ax.set_title("B. Compatible Localized Edit — Vanilla SGD (No Step-1 Flip)")
    ax.set_ylim(min(all_b_vals) * 0.45, max(all_b_vals) * 6.5)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel C: Incompatible Control Edit (XOR Parity) under Adam — Double Dissociation!
    ax = axes2[1, 0]
    series_fg_c = [
        ("Sparse-DAG (Incompat)", c_efe, "incompat_adam_sparse_mean_sd"),
        ("Dense UFR+X (Incompat)", c_ufrx, "incompat_adam_ufrx_mean_sd"),
        ("Dense SGD Twin (Incompat)", c_sgd, "incompat_adam_sgdtwin_mean_sd"),
    ]
    all_c_vals: list[float] = []
    for s_i, (lbl, col, m_k) in enumerate(series_fg_c):
        means = [max(1e-6, results[t]["arm_summary"]["cascading_efe"][m_k][0]) for t in teacher_keys]
        all_c_vals.extend(means)
        bars_c = ax.bar(
            x + (s_i - 1.0) * w3, means, width=w3,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
        _annotate_bars_log(ax, bars_c, means)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Held-Out Forgetting MSE (~M, log scale)")
    ax.set_title("C. Incompatible XOR Control — Adam (Double-Dissociation)")
    ax.set_ylim(min(all_c_vals) * 0.45, max(all_c_vals) * 6.0)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel D: Proposition 6 Step-1 & Step-2 Off-Support Weight Awakening (Adam vs SGD)
    ax = axes2[1, 1]
    aw_series = [
        ("Adam Step-1 (> 0.5 lr)", "#D55E00", "adam_step1_wL_awaken_frac"),
        ("Adam Step-2 (> 0.5 lr)", "#E69F00", "adam_step2_wprev_awaken_frac"),
        ("SGD Step-1 (> 0.5 lr)", "#0072B2", "sgd_step1_wL_awaken_frac"),
        ("SGD Step-2 (> 0.5 lr)", "#56B4E9", "sgd_step2_wprev_awaken_frac"),
    ]
    for s_i, (lbl, col, p_k) in enumerate(aw_series):
        vals = [100.0 * results[t]["prop6_awakening_summary"][p_k] for t in teacher_keys]
        bars_d = ax.bar(
            x + (s_i - 1.5) * w, vals, width=w,
            color=col, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92,
        )
        if s_i == 0:
            for b_rect, v_val in zip(bars_d, vals):
                ax.annotate(
                    f"{v_val:.1f}%",
                    xy=(b_rect.get_x() + b_rect.get_width() / 2.0, v_val + 2.0),
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#D55E00",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Off-Support Zero Weights Awakened (%)")
    ax.set_title("D. Prop. 6 Mechanism: Dense UFR+X Off-Support Awakening")
    ax.set_ylim(0, 142.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

    fig2.suptitle(
        f"Phase 1 (Track 1): 4-Way Adam vs. Vanilla-SGD UFR+X Continual-Edit Double-Dissociation ({len(results[teacher_keys[0]]['seeds'])} Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig2.tight_layout(rect=(0.01, 0.01, 0.99, 0.955))
    path2 = fig_dir / "track1_forgetting_flip.png"
    fig2.savefig(path2, dpi=220)
    plt.close(fig2)

    return {
        "ufr_showdown": _repo_rel_posix(path1),
        "forgetting_flip": _repo_rel_posix(path2),
    }


# ---------------------------------------------------------------------------
# Summary CSV & Publication Markdown Report Renderer (100% JSON Parity)
# ---------------------------------------------------------------------------


def _write_summary_csv(results: dict[str, dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "teacher",
        "model_id",
        "sae_id",
        "arm",
        "total_evals",
        "num_niches_mean",
        "num_niches_sd",
        "max_u_detail_mean",
        "max_u_detail_sd",
        "efe_novel_frac_mean",
        "efe_novel_frac_sd",
        "sgd_novel_frac_mean",
        "sgd_novel_frac_sd",
        "novel_ratio_sgd_over_efe",
        "efe_pca_sym_mean",
        "efe_pca_sym_sd",
        "sgd_pca_sym_mean",
        "sgd_pca_sym_sd",
        "efe_fact_r_mean",
        "efe_fact_r_sd",
        "sgd_fact_r_mean",
        "sgd_fact_r_sd",
        "compat_adam_sparse_mse_mean",
        "compat_adam_ufrx_mse_mean",
        "compat_adam_sgdtwin_mse_mean",
        "compat_adam_relutwin_mse_mean",
        "compat_sgd_sparse_mse_mean",
        "compat_sgd_ufrx_mse_mean",
        "compat_sgd_sgdtwin_mse_mean",
        "incompat_adam_sparse_mse_mean",
        "incompat_adam_sgdtwin_mse_mean",
        "max_layerize_diff",
        "sgd_twin_r2_mean",
        "sgd_twin_psnr_mean",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t_key, td in results.items():
            for arm_k in ("cascading_efe", "flat_efe", "fixed_goal"):
                asum = td["arm_summary"][arm_k]
                efe_n = asum["efe_novel_frac_mean_sd"][0]
                sgd_n = asum["sgd_novel_frac_mean_sd"][0]
                writer.writerow(
                    {
                        "teacher": t_key,
                        "model_id": td["model_id"],
                        "sae_id": td["sae_id"],
                        "arm": arm_k,
                        "total_evals": asum["total_evals"],
                        "num_niches_mean": f"{asum['num_niches_mean_sd'][0]:.6f}",
                        "num_niches_sd": f"{asum['num_niches_mean_sd'][1]:.6f}",
                        "max_u_detail_mean": f"{asum['max_u_detail_mean_sd'][0]:.6f}",
                        "max_u_detail_sd": f"{asum['max_u_detail_mean_sd'][1]:.6f}",
                        "efe_novel_frac_mean": f"{efe_n:.6f}",
                        "efe_novel_frac_sd": f"{asum['efe_novel_frac_mean_sd'][1]:.6f}",
                        "sgd_novel_frac_mean": f"{sgd_n:.6f}",
                        "sgd_novel_frac_sd": f"{asum['sgd_novel_frac_mean_sd'][1]:.6f}",
                        "novel_ratio_sgd_over_efe": f"{(sgd_n / max(1e-12, efe_n)):.6f}",
                        "efe_pca_sym_mean": f"{asum['efe_pca_sym_mean_sd'][0]:.6f}",
                        "efe_pca_sym_sd": f"{asum['efe_pca_sym_mean_sd'][1]:.6f}",
                        "sgd_pca_sym_mean": f"{asum['sgd_pca_sym_mean_sd'][0]:.6f}",
                        "sgd_pca_sym_sd": f"{asum['sgd_pca_sym_mean_sd'][1]:.6f}",
                        "efe_fact_r_mean": f"{asum['efe_fact_r_mean_sd'][0]:.6f}",
                        "efe_fact_r_sd": f"{asum['efe_fact_r_mean_sd'][1]:.6f}",
                        "sgd_fact_r_mean": f"{asum['sgd_fact_r_mean_sd'][0]:.6f}",
                        "sgd_fact_r_sd": f"{asum['sgd_fact_r_mean_sd'][1]:.6f}",
                        "compat_adam_sparse_mse_mean": f"{asum['compat_adam_sparse_mean_sd'][0]:.8f}",
                        "compat_adam_ufrx_mse_mean": f"{asum['compat_adam_ufrx_mean_sd'][0]:.8f}",
                        "compat_adam_sgdtwin_mse_mean": f"{asum['compat_adam_sgdtwin_mean_sd'][0]:.8f}",
                        "compat_adam_relutwin_mse_mean": f"{asum['compat_adam_relutwin_mean_sd'][0]:.8f}",
                        "compat_sgd_sparse_mse_mean": f"{asum['compat_sgd_sparse_mean_sd'][0]:.8f}",
                        "compat_sgd_ufrx_mse_mean": f"{asum['compat_sgd_ufrx_mean_sd'][0]:.8f}",
                        "compat_sgd_sgdtwin_mse_mean": f"{asum['compat_sgd_sgdtwin_mean_sd'][0]:.8f}",
                        "incompat_adam_sparse_mse_mean": f"{asum['incompat_adam_sparse_mean_sd'][0]:.8f}",
                        "incompat_adam_sgdtwin_mse_mean": f"{asum['incompat_adam_sgdtwin_mean_sd'][0]:.8f}",
                        "max_layerize_diff": f"{td['max_layerize_diff_all_ports']:.3e}",
                        "sgd_twin_r2_mean": f"{td['twin_parity_summary']['sgd_r2_mean']:.6f}",
                        "sgd_twin_psnr_mean": f"{td['twin_parity_summary']['sgd_psnr_mean']:.4f}",
                    }
                )


def _write_markdown_report(summary: dict[str, Any], report_path: Path) -> None:
    teachers = summary["teachers"]
    figs = summary["figures"]
    verdict = summary["h4_verdict"]
    n = len(summary["seeds"])
    audit_cfg = summary.get("provenance", {}).get("config", {}).get("cfg", {}).get("audit", {})
    lr_adam, lr_sgd = float(audit_cfg.get("forgetting_lr_adam", 5e-3)), float(audit_cfg.get("forgetting_lr_sgd", 8e-2))

    def _burst_kept(arm: dict[str, Any]) -> str:
        share = arm.get("burst_descent_retention_mean_sd", [math.nan])[0]
        return f"{100.0 * share:.0f}%" if math.isfinite(share) else "not recorded"

    def _pm(pair: Sequence[float], prec: int = 3) -> str:
        return f"{pair[0]:.{prec}f} ± {pair[1]:.{prec}f}"

    lines: list[str] = [
        "# Phase 1 (Track 1) Report: Weight-Space FER-Teacher → UFR-Student Proof Engine (Table 1 / Hypothesis H4)",
        "",
        f"**Timestamp (UTC):** `{summary['timestamp_utc']}`  ",
        f"**Mode:** `{summary['mode']}` | **Seeds:** `{summary['seeds']}` | **Total Wall Time:** `{summary['total_wall_time_s']:.1f} s`  ",
        f"**Overall Phase 1 / Hypothesis H4 Verdict:** **`{verdict['status']}`** — {verdict['headline']}",
        "",
        "---",
        "",
        "## 1. Executive Table 1 — Weight-Space FER → UFR Showdown (Cascading EFE vs. Parity Dense Twins)",
        "",
        f"All values are exact {n}-seed means ± sample SD (`ddof=1`), with paired `k/{n}` win counts, exact `2^{n} = {1 << n}` sign-flip permutation `p`-values (`p_two` / `p_one`), raw-float ratios, and paired-t 95% intervals.",
        "",
        "| Frozen Teacher | Ports (`max|Δ|`) | SGD Twin Parity (`R²` / `PSNR`) | Novel Maps (`EFE` vs `SGD`, Ratio) | PCA `L_G^PCA` (`EFE` vs `SGD`, Wins) | Active `Fact(r)` (`EFE` vs `SGD`, Wins) | Active Jitter (`EFE` vs `SGD`) | Core H4 Gates |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for t_key, td in teachers.items():
        asum = td["arm_summary"]["cascading_efe"]
        ps = td["paired_stats"]
        tp = td["twin_parity_summary"]
        n_s = len(td["seeds"])
        nov_st = ps["casc_efe_vs_sgd_novel_frac"]
        pca_st = ps["casc_efe_vs_sgd_pca_sym"]
        fac_st = ps["casc_efe_vs_sgd_fact_r"]
        jit_st = ps["casc_efe_vs_sgd_jitter"]
        g_ok = td["h4_registered_gates"]["verdict"]  # registered H4 row, not the legacy gates
        lines.append(
            f"| `{t_key}` | `{td['num_ports_audited']}` (`{td['max_layerize_diff_all_ports']:.2e}`) "
            f"| `{tp['sgd_r2_mean']:.4f}` / `{tp['sgd_psnr_mean']:.1f} dB` "
            f"| `{_pm(asum['efe_novel_frac_mean_sd'])}` vs `{_pm(asum['sgd_novel_frac_mean_sd'])}` (**{nov_st['ratio_b_over_a']:.2f}x**, `{nov_st['a_wins']}/{n_s}`) "
            f"| `{_pm(asum['efe_pca_sym_mean_sd'])}` vs `{_pm(asum['sgd_pca_sym_mean_sd'])}` (`{pca_st['a_wins']}/{n_s}`, `p2={pca_st['p_two_sided']:.4f}`) "
            f"| `{_pm(asum['efe_fact_r_mean_sd'])}` vs `{_pm(asum['sgd_fact_r_mean_sd'])}` (`{fac_st['a_wins']}/{n_s}`) "
            f"| `{asum['efe_jitter_mean_sd'][0]:.4f}` vs `{asum['sgd_jitter_mean_sd'][0]:.4f}` (`{jit_st['a_wins']}/{n_s}`) "
            f"| **{g_ok}** |"
        )

    shares = {
        t_key: td["arm_summary"]["cascading_efe"].get("efe_novel_frac_no_pass_through_mean_sd") for t_key, td in teachers.items()
    }
    if any(v is not None and math.isfinite(v[0]) for v in shares.values()):
        listed = "; ".join(f"`{k}`: `{_pm(v)}`" for k, v in shares.items() if v is not None)
        lines.extend(
            [
                "",
                "Novel-map share of the Cascading EFE circuits over their structural units alone, pass-through copies left out "
                f"of count and denominator: {listed}.",
            ]
        )
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 4-Way Adam & Vanilla-SGD `UFR+X` Continual-Edit Double-Dissociation",
            "",
            f"Held-out unsupervised forgetting MSE (`~M`, lower = better) under identical fine-tuning steps (`Adam lr={lr_adam:g}` vs `Vanilla SGD lr={lr_sgd:g}`) on UFR-compatible localized concept edits vs. entangled 4-axis XOR incompatible controls, alongside Proposition 6 Step-1/Step-2 off-support weight awakening:",
            "",
            "| Frozen Teacher | Compat Adam: `Sparse-DAG` | Compat Adam: `Dense UFR+X` | Compat Adam: `Dense SGD Twin` | Compat Adam: `Dense ReLU Twin` | Compat Wins (`Sp<SGD` / `Sp<UFRX`) | Compat Vanilla SGD (`Sp` / `UFR+X` / `SGD Twin`) | Incompat XOR Adam (`Sp` / `UFR+X` / `SGD Twin`) | Prop. 6 Step-1 Off-Support Awaken (`Adam` vs `SGD`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for t_key, td in teachers.items():
        asum = td["arm_summary"]["cascading_efe"]
        ps = td["paired_stats"]
        p6 = td["prop6_awakening_summary"]
        n_s = len(td["seeds"])
        w_sgd = ps["compat_adam_sparse_vs_sgdtwin"]["a_wins"]
        w_ufrx = ps["compat_adam_sparse_vs_ufrx"]["a_wins"]
        r_sgd = ps["compat_adam_sparse_vs_sgdtwin"]["ratio_b_over_a"]
        r_ufrx = ps["compat_adam_sparse_vs_ufrx"]["ratio_b_over_a"]
        lines.append(
            f"| `{t_key}` "
            f"| `{asum['compat_adam_sparse_mean_sd'][0]:.5f} ± {asum['compat_adam_sparse_mean_sd'][1]:.5f}` "
            f"| `{asum['compat_adam_ufrx_mean_sd'][0]:.5f}` (`{r_ufrx:.2f}x`) "
            f"| `{asum['compat_adam_sgdtwin_mean_sd'][0]:.5f}` (`{r_sgd:.2f}x`) "
            f"| `{asum['compat_adam_relutwin_mean_sd'][0]:.5f}` "
            f"| `{w_sgd}/{n_s}` / `{w_ufrx}/{n_s}` "
            f"| `{asum['compat_sgd_sparse_mean_sd'][0]:.5f}` / `{asum['compat_sgd_ufrx_mean_sd'][0]:.5f}` / `{asum['compat_sgd_sgdtwin_mean_sd'][0]:.5f}` "
            f"| `{asum['incompat_adam_sparse_mean_sd'][0]:.5f}` / `{asum['incompat_adam_ufrx_mean_sd'][0]:.5f}` / `{asum['incompat_adam_sgdtwin_mean_sd'][0]:.5f}` "
            f"| `{100.0*p6['adam_step1_wL_awaken_frac']:.1f}%` vs `{100.0*p6['sgd_step1_wL_awaken_frac']:.1f}%` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Exact-Budget 3-Arm Comparison (`Cascading EFE` vs. `Flat Branching EFE` vs. `Fixed-Goal Direct`)",
            "",
            "| Frozen Teacher | Eval Budget / Arm | Arm | Niches | Max `u_detail_EoT` | Top-8 `u_detail_EoT` | Burst Niches Headed by the Elite or a Descendant / Outer Cascades | Novel Maps Frac (`EFE`) | PCA `L_G^PCA` (`EFE`) | Active `Fact(r)` (`EFE`) | Compat Adam `Sparse-DAG` MSE |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for t_key, td in teachers.items():
        for arm_k in ("cascading_efe", "flat_efe", "fixed_goal"):
            a = td["arm_summary"][arm_k]
            ret_str = (
                f"`{_burst_kept(a)}` / `{a['outer_cascades_mean_sd'][0]:.1f}`"
                if arm_k == "cascading_efe"
                else "—"
            )
            lines.append(
                f"| `{t_key}` | `{a['total_evals']}` | `{arm_k}` "
                f"| `{_pm(a['num_niches_mean_sd'], 1)}` "
                f"| `{_pm(a['max_u_detail_mean_sd'], 3)}` "
                f"| `{_pm(a['top8_u_detail_mean_sd'], 3)}` "
                f"| {ret_str} "
                f"| `{_pm(a['efe_novel_frac_mean_sd'], 3)}` "
                f"| `{_pm(a['efe_pca_sym_mean_sd'], 3)}` "
                f"| `{_pm(a['efe_fact_r_mean_sd'], 3)}` "
                f"| `{a['compat_adam_sparse_mean_sd'][0]:.5f}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 4. Exact Paired Statistical Details (`2^{n}` Sign-Flip & Paired-t 95% Intervals)",
            "",
            "| Teacher | Comparison | `A` Mean ± SD | `B` Mean ± SD | Wins (`A`) | Exact `p_two` / `p_one` | Paired-t 95% CI (`A - B`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    key_comps = [
        ("casc_efe_vs_sgd_novel_frac", "Novel Maps: Casc EFE vs SGD Twin (↓)"),
        ("casc_efe_vs_sgd_pca_sym", "PCA L_G^PCA: Casc EFE vs SGD Twin (↓)"),
        ("casc_efe_vs_sgd_fact_r", "Active Fact(r): Casc EFE vs SGD Twin (↑)"),
        ("compat_adam_sparse_vs_sgdtwin", "Compat Adam MSE: Sparse vs SGD Twin (↓)"),
        ("compat_adam_sparse_vs_ufrx", "Compat Adam MSE: Sparse vs Dense UFR+X (↓)"),
        ("compat_ufrx_sgd_vs_adam", "Compat UFR+X MSE: Vanilla SGD vs Adam (↓)"),
        ("casc_vs_flat_max_u_detail", "Max u_detail_EoT: Cascading vs Flat (↑)"),
        ("casc_vs_fixedgoal_novel_frac", "Novel Maps: Casc EFE vs Fixed-Goal (↓)"),
        ("casc_vs_fixedgoal_pca_sym", "PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓)"),
    ]
    for t_key, td in teachers.items():
        n_s = len(td["seeds"])
        for ck, label in key_comps:
            st = td["paired_stats"][ck]
            lines.append(
                f"| `{t_key}` | {label} "
                f"| `{st['a_mean']:.5f} ± {st['a_sd']:.5f}` "
                f"| `{st['b_mean']:.5f} ± {st['b_sd']:.5f}` "
                f"| `{st['a_wins']}/{n_s}` "
                f"| `{st['p_two_sided']:.4f}` / `{st['p_one_sided']:.4f}` "
                f"| `[{st['ci95_diff_lo']:.5f}, {st['ci95_diff_hi']:.5f}]` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Honest Hypothesis H4 / Phase 1 Go/No-Go Audit & Caveats",
            "",
            f"- **Verdict:** **`{verdict['status']}`**",
            f"- **Summary:** {verdict['headline']}",
        ]
    )
    for note in verdict["details"]:
        lines.append(f"- {note}")

    lines.extend(["", "### Brutally Honest Scientific Nuances (Dynamically Derived From `summary.json`)"])

    def _mean_off_support_pct(td: dict[str, Any], arm_k: str = "cascading_efe") -> float:
        recs = td.get("per_seed", {}).get(arm_k, [])
        vals = [float(r.get("off_support_fraction", 0.0)) for r in recs]
        return 100.0 * (sum(vals) / max(1, len(vals)))

    def _count(comparison: str, key: str) -> str:
        """On how many of the listed teachers the mean of the first arm is on the better side."""
        better = 0
        for k in teachers if key == "all" else llm_keys:
            st = teachers[k]["paired_stats"][comparison]
            higher = comparison.endswith("fact_r")
            better += st["diff_mean"] > 0 if higher else st["diff_mean"] < 0
        return f"{better} of {len(teachers) if key == 'all' else len(llm_keys)}"

    llm_keys = [k for k in teachers if k != "algo_mod_p17"]
    if llm_keys:
        tot_llm_ports = sum(int(teachers[k]["num_ports_audited"]) for k in llm_keys)
        max_llm_diff = max(float(teachers[k]["max_layerize_diff_all_ports"]) for k in llm_keys)
        r2_vals = [float(teachers[k]["twin_parity_summary"]["sgd_r2_mean"]) for k in llm_keys]
        psnr_vals = [float(teachers[k]["twin_parity_summary"]["sgd_psnr_mean"]) for k in llm_keys]
        nov_parts = ", ".join(
            f"`{k}`: `{teachers[k]['paired_stats']['casc_efe_vs_sgd_novel_frac']['ratio_b_over_a']:.2f}×` "
            f"(`{teachers[k]['paired_stats']['casc_efe_vs_sgd_novel_frac']['a_wins']}/{len(teachers[k]['seeds'])}`)"
            for k in llm_keys
        )
        pca_parts = ", ".join(
            f"`{k}`: `{100.0 * (teachers[k]['arm_summary']['cascading_efe']['efe_pca_sym_mean_sd'][0] - teachers[k]['arm_summary']['cascading_efe']['sgd_pca_sym_mean_sd'][0]) / max(1e-12, teachers[k]['arm_summary']['cascading_efe']['sgd_pca_sym_mean_sd'][0]):+.1f}%` "
            f"(`{teachers[k]['paired_stats']['casc_efe_vs_sgd_pca_sym']['a_wins']}/{len(teachers[k]['seeds'])}`)"
            for k in llm_keys
        )
        fg_parts = ", ".join(
            f"`{k}`: Sp<SGD `{teachers[k]['paired_stats']['compat_adam_sparse_vs_sgdtwin']['a_wins']}/{len(teachers[k]['seeds'])}`, "
            f"Sp<UFR+X `{teachers[k]['paired_stats']['compat_adam_sparse_vs_ufrx']['a_wins']}/{len(teachers[k]['seeds'])}`, "
            f"SGD<Adam(UFR+X) `{teachers[k]['paired_stats']['compat_ufrx_sgd_vs_adam']['a_wins']}/{len(teachers[k]['seeds'])}`, "
            f"Prop. 6 Step-1 `{100.0 * teachers[k]['prop6_awakening_summary']['adam_step1_wL_awaken_frac']:.1f}%` vs `{100.0 * teachers[k]['prop6_awakening_summary']['sgd_step1_wL_awaken_frac']:.1f}%`"
            for k in llm_keys
        )
        lines.append(
            f"- **Frozen LLM+SAE Teachers ({', '.join(f'`{k}`' for k in llm_keys)}):** "
            f"All `{tot_llm_ports}/{tot_llm_ports}` `LayerizedDAG` ports are lossless (`max|Δ| <= {max_llm_diff:.2e}`), "
            f"behavioral-parity Dense SGD twins reach `R² = {min(r2_vals):.4f}–{max(r2_vals):.4f}` "
            f"(`{min(psnr_vals):.1f}–{max(psnr_vals):.1f} dB` PSNR). Against its dense SGD twin, Cascading EFE has the lower mean novel-map fraction on "
            f"{_count('casc_efe_vs_sgd_novel_frac', 'llm')} teachers ({nov_parts}) and the lower mean PCA symmetry energy `L_G^PCA` on "
            f"{_count('casc_efe_vs_sgd_pca_sym', 'llm')} ({pca_parts}); after the fixed number of Adam steps on the compatible edit its mean forgetting is lower on "
            f"{_count('compat_adam_sparse_vs_sgdtwin', 'llm')} ({fg_parts})."
        )

        # Active column-sweep Fact(r) nuance dynamically computed with exact measured off_support_fraction!
        fact_llm_parts = ", ".join(
            f"`{k}`: EFE `{teachers[k]['arm_summary']['cascading_efe']['efe_fact_r_mean_sd'][0]:.3f}` vs "
            f"SGD Twin `{teachers[k]['arm_summary']['cascading_efe']['sgd_fact_r_mean_sd'][0]:.3f}` "
            f"(`{teachers[k]['paired_stats']['casc_efe_vs_sgd_fact_r']['a_wins']}/{len(teachers[k]['seeds'])}`, "
            f"mean off-support `{_mean_off_support_pct(teachers[k]):.1f}%`)"
            for k in llm_keys
        )
        fact_vs_fg_parts = ", ".join(
            f"`{k}`: `{teachers[k]['arm_summary']['cascading_efe']['efe_fact_r_mean_sd'][0]:.3f}` vs `{teachers[k]['arm_summary']['fixed_goal']['efe_fact_r_mean_sd'][0]:.3f}`"
            f" (`{teachers[k]['paired_stats']['casc_vs_fixedgoal_fact_r']['a_wins']}/{len(teachers[k]['seeds'])}`)"
            for k in teachers
        )
        off_pcts = [_mean_off_support_pct(teachers[k]) for k in llm_keys]
        off_range_str = (
            f"{off_pcts[0]:.1f}%"
            if len(off_pcts) == 1
            else f"{min(off_pcts):.1f}%–{max(off_pcts):.1f}%"
        )
        lines.append(
            f"- **Active Column-Sweep `Fact(r)`:** Under dense column perturbations `W_l[:, j] + delta * u`, Cascading EFE has the higher mean `Fact(r)` than its "
            f"dense SGD twin on {_count('casc_efe_vs_sgd_fact_r', 'llm')} LLM teachers ({fact_llm_parts}). A dense unit vector `u` also perturbs the off-support weights "
            f"that are exactly zero in the evolved network (`{off_range_str}` of its weights), so that this comparison is not between equal perturbations. Against the "
            f"Fixed-Goal networks its mean is higher on {_count('casc_vs_fixedgoal_fact_r', 'all')} benchmarks ({fact_vs_fg_parts})."
        )

        # Goal-Free Cascading EFE vs Fixed-Goal Direct dynamic summary
        arm_parts = "; ".join(
            f"`{k}`: Casc `{teachers[k]['arm_summary']['cascading_efe']['num_niches_mean_sd'][0]:.1f}` niches "
            f"(max `u_detail` `{teachers[k]['arm_summary']['cascading_efe']['max_u_detail_mean_sd'][0]:.3f}` vs "
            f"Flat `{teachers[k]['arm_summary']['flat_efe']['max_u_detail_mean_sd'][0]:.3f}` "
            f"[`{teachers[k]['paired_stats']['casc_vs_flat_max_u_detail']['a_wins']}/{len(teachers[k]['seeds'])}`], "
            f"Fixed-Goal `{teachers[k]['arm_summary']['fixed_goal']['num_niches_mean_sd'][0]:.1f}` niches / "
            f"`{teachers[k]['arm_summary']['fixed_goal']['max_u_detail_mean_sd'][0]:.3f}`), "
            f"burst niches headed by the elite or a descendant: `{_burst_kept(teachers[k]['arm_summary']['cascading_efe'])}`, "
            f"`{teachers[k]['arm_summary']['cascading_efe']['outer_cascades_mean_sd'][0]:.1f}` outer cascades, "
            f"Compat Adam Sparse MSE `{teachers[k]['arm_summary']['cascading_efe']['compat_adam_sparse_mean_sd'][0]:.5f}` vs Fixed-Goal `{teachers[k]['arm_summary']['fixed_goal']['compat_adam_sparse_mean_sd'][0]:.5f}`"
            for k in llm_keys
        )
        lines.append(
            f"- **Goal-Free Cascading EFE vs. Flat Branching & Fixed-Goal Direct:** {arm_parts}."
        )

    if "algo_mod_p17" in teachers:
        td_a = teachers["algo_mod_p17"]
        as_a = td_a["arm_summary"]["cascading_efe"]
        ps_a = td_a["paired_stats"]
        tp_a = td_a["twin_parity_summary"]
        n_sa = len(td_a["seeds"])
        lines.append(
            f"- **Algorithmic Companion (`algo_mod_p17`) Compactness Nuance:** "
            f"On the `Z_17 x Z_17` torus (mean off-support `{_mean_off_support_pct(td_a):.1f}%`), "
            f"Cascading EFE against its dense SGD twin: novel maps (ratio twin / EFE `{ps_a['casc_efe_vs_sgd_novel_frac']['ratio_b_over_a']:.2f}×`, `{ps_a['casc_efe_vs_sgd_novel_frac']['a_wins']}/{n_sa}`), "
            f"active `Fact(r)` (`{as_a['efe_fact_r_mean_sd'][0]:.3f}` vs `{as_a['sgd_fact_r_mean_sd'][0]:.3f}`, `{ps_a['casc_efe_vs_sgd_fact_r']['a_wins']}/{n_sa}`), "
            f"mean Compatible Adam forgetting (ratio twin / EFE `{ps_a['compat_adam_sparse_vs_sgdtwin']['ratio_b_over_a']:.2f}×`: "
            f"`{as_a['compat_adam_sparse_mean_sd'][0]:.5f}` vs `{as_a['compat_adam_sgdtwin_mean_sd'][0]:.5f}`, `{ps_a['compat_adam_sparse_vs_sgdtwin']['a_wins']}/{n_sa}` wins), "
            f"`PCA L_G` `{ps_a['casc_efe_vs_sgd_pca_sym']['a_wins']}/{n_sa}`; the twins fit with mean `R² = {tp_a['sgd_r2_mean']:.4f}` at `{tp_a['sgd_psnr_mean']:.1f} dB`."
        )

    lines.extend(["", "## Stage 2 Controls: EFE Against Every Control Arm, Twin Parity per Port, Matched Adaptation", ""])
    for t_key, td in teachers.items():
        s2 = td.get("stage2_controls")
        if not s2:
            continue
        pc = s2["parity_criterion"]
        pps = s2["port_parity_summary"]
        lines.append(f"#### Teacher `{t_key}`")
        lines.append("")
        lines.append(
            f"Twin parity criterion: R² ≥ `{pc['r2_min']}` and PSNR ≥ `{pc['psnr_min_db']}` dB for twins `{pc['required_twins']}`. "
            f"Ports audited `{pps['num_ports']}`, included `{pps['num_ports_included']}`, excluded `{pps['num_ports_excluded']}` "
            f"from `{', '.join(pc['applies_to'])}`."
        )
        lines.append("")
        lines.append("| Twin | Ports | Missing parity | R² min | R² mean | PSNR min (dB) | PSNR mean (dB) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tw, ts in pps["per_twin"].items():
            lines.append(
                f"| `{tw}` | `{ts['n']}` | `{ts['n_missing_parity']}` | `{ts['r2_min']:.4f}` | `{ts['r2_mean']:.4f}` "
                f"| `{ts['psnr_min']:.2f}` | `{ts['psnr_mean']:.2f}` |"
            )
        lines.append("")
        lines.append("| Arm | Seed | Elite | Twin R² / PSNR (per twin) | Included |")
        lines.append("| :--- | :---: | :---: | :--- | :---: |")
        for port in s2["port_parity"]:
            tw_s = "; ".join(f"{n}: {t['r2']:.4f} / {t['psnr']:.1f} dB" for n, t in port["twins"].items())
            lines.append(f"| `{port['arm']}` | `{port['seed']}` | `{port['elite_index']}` | {tw_s} | `{port['port_ok']}` |")
        lines.append("")
        lines.extend(render_control_comparison_markdown(s2["efe_vs_controls"], title=f"`{t_key}`: Cascading EFE against Flat, Fixed-Goal and its own twins"))
        for arm, blk in s2["arm_vs_own_twins"].items():
            lines.extend(render_control_comparison_markdown(blk, title=f"`{t_key}`: `{arm}` against its own twins"))
        ma = s2.get("matched_adaptation")
        if ma:
            lines.extend(render_matched_adaptation_readings(ma, t_key))
        else:
            lines.append("Matched-adaptation sweep not run (`audit.matched_adaptation.enabled` false and `--matched-adaptation` not given).")
            lines.append("")

    lines.extend(
        [
            "",
            "### Artifacts Generated (Repo-Relative POSIX Paths)",
            f"- Summary JSON: `{summary['artifacts']['summary_json']}`",
            f"- Summary CSV: `{summary['artifacts']['summary_csv']}`",
            f"- Showdown Figure: `{figs['ufr_showdown']}`",
            f"- Forgetting Flip Figure: `{figs['forgetting_flip']}`",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_h4_verdict(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Overall H4 verdict from the registered gates (``h4_registered_gates``) of every LLM teacher.

    The status is the registered verdict combined over the LLM+SAE teachers (the algorithmic
    companion ``algo_mod_p17`` is reported, not gated): NO-GO when any registered refutation clause
    fires for any LLM teacher, GO only when every confirmation clause passes for all of them, PARTIAL
    otherwise. The script's older per-teacher gates stay in the details as ``legacy gates``.
    """
    llm_teachers = [k for k in results if k != "algo_mod_p17"] or list(results)
    registered = {k: results[k]["h4_registered_gates"]["verdict"] for k in llm_teachers}
    overall = combine_h4_verdicts(registered)

    details: list[str] = []
    for t_key, td in results.items():
        reg = td["h4_registered_gates"]
        clause_txt = "; ".join(f"`{c['id']}`={c['status']}" for c in reg["clauses"])
        details.append(
            f"`{t_key}` registered H4 gates ({'gated' if t_key in llm_teachers else 'companion, not gated'}): "
            f"**{reg['verdict']}** (fired refutations {reg['fired_refutations'] or '-'}, failed confirmations "
            f"{reg['failed_confirmations'] or '-'}, undetermined {reg['undetermined'] or '-'}). Clauses: {clause_txt}."
        )
    for t_key, td in results.items():
        g = td["gates"]
        ps = td["paired_stats"]
        dd = td["double_dissociation_summary"]
        n_s = len(td["seeds"])
        details.append(
            f"`{t_key}` legacy gates: lossless=`{g['lossless_ports_le_1e5']}` (max|Δ|=`{td['max_layerize_diff_all_ports']:.2e}`), "
            f"SGD parity=`{g['dense_sgd_twin_parity']}` (R²=`{td['twin_parity_summary']['sgd_r2_mean']:.4f}`, "
            f"PSNR=`{td['twin_parity_summary']['sgd_psnr_mean']:.1f} dB`), "
            f"novel=`{g['novel_maps_ge_2_5x_and_4of5']}` (`{ps['casc_efe_vs_sgd_novel_frac']['ratio_b_over_a']:.2f}x`, `{ps['casc_efe_vs_sgd_novel_frac']['a_wins']}/{n_s}`), "
            f"PCA L_G=`{g['pca_lg_beats_sgd_4of5']}` (`{ps['casc_efe_vs_sgd_pca_sym']['a_wins']}/{n_s}`), "
            f"Adam UFR+X=`{g['adam_ufrx_forgetting_beats_both_4of5']}` (Sp<SGD `{ps['compat_adam_sparse_vs_sgdtwin']['a_wins']}/{n_s}`, Sp<UFRX `{ps['compat_adam_sparse_vs_ufrx']['a_wins']}/{n_s}`), "
            f"dissociation=`{g['incompatible_control_dissociation']}` "
            f"(compat_ratio=`{dd['compat_adam_sgdtwin_over_sparse_ratio']:.2f}x` vs incompat_ratio=`{dd['incompat_adam_sgdtwin_over_sparse_ratio']:.2f}x`, "
            f"compat_adapt=`{dd['compat_adam_sparse_adapt_ratio_mean']:.3f}` vs incompat_adapt=`{dd['incompat_adam_sparse_adapt_ratio_mean']:.3f}`)."
        )

    if overall == "NO-GO":
        fired = {k: results[k]["h4_registered_gates"]["fired_refutations"] for k in llm_teachers
                 if results[k]["h4_registered_gates"]["fired_refutations"]}
        status = "NO-GO (REGISTERED H4 REFUTATION CLAUSE FIRED)"
        headline = f"A registered H4 refutation clause fired: {fired}."
    elif overall == "GO":
        status = "GO (REGISTERED H4 GATES PASSED)"
        headline = "Every registered H4 confirmation clause passed and no refutation clause fired on every LLM+SAE teacher."
    else:
        status = "PARTIAL (REGISTERED H4 GATES NOT ALL MET)"
        headline = ("No registered H4 refutation clause fired, but at least one confirmation clause failed or could not be "
                    "evaluated; see the per-teacher clauses below.")

    return {"status": status, "headline": headline, "details": details, "registered_verdict": overall,
            "registered_by_teacher": registered}


def _load_or_extract_teacher(
    teacher_key: str,
    cfg: dict[str, Any],
    cache_dir: Path,
    *,
    num_threads: int,
    cpu_bf16: bool,
    force_extract: bool = False,
) -> TeacherConceptDataset:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{teacher_key}_corpus_dataset.pt"
    cache_meta_path = cache_dir / f"{teacher_key}_corpus_dataset.meta.json"
    cache_cfg_payload = {
        "teacher_key": str(teacher_key),
        "corpus": cfg.get("corpus", {}),
        "teacher": cfg.get("teachers", {}).get(teacher_key, {}),
        "cpu_bf16": bool(cpu_bf16),
    }
    cache_fp = hashlib.sha256(
        json.dumps(cache_cfg_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    if cache_path.exists() and not force_extract:
        meta_ok = False
        if cache_meta_path.exists():
            try:
                with open(cache_meta_path, "r", encoding="utf-8") as mf:
                    meta_ok = json.load(mf).get("cache_fingerprint") == cache_fp
            except Exception:
                meta_ok = False
        if meta_ok:
            print(f"[{teacher_key}] Loading fingerprint-matched cached TeacherConceptDataset from {_repo_rel_posix(cache_path)}")
            return TeacherConceptDataset.load(str(cache_path))
        print(f"[{teacher_key}] Cache fingerprint mismatch for {_repo_rel_posix(cache_path)}; rebuilding.")

    corpus_cfg = cfg["corpus"]
    # I15: the templated synthetic corpus is used only when the config asks for it explicitly;
    # otherwise a missing or short WikiText-2 cache raises instead of silently changing the data.
    texts, corpus_src = load_multidomain_corpus(
        n_docs=int(corpus_cfg["n_docs"]),
        seed=int(corpus_cfg["seed"]),
        allow_synthetic_fallback=bool(corpus_cfg.get("allow_synthetic_fallback", False)),
    )
    dtype = torch.bfloat16 if cpu_bf16 else torch.float32
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    t_cfg = cfg["teachers"][teacher_key]
    model_id = str(t_cfg["model_id"])
    sae_repo = str(t_cfg["sae_repo_id"])
    loader = str(t_cfg["sae_loader"])
    hook_layer = int(t_cfg["hook_layer"])
    early_layer = int(t_cfg["early_layer"])
    t_name = str(t_cfg["teacher_name"])

    print(f"\n[{t_name}] Extracting N={len(texts)} corpus fields from {model_id} (L{hook_layer}) + {sae_repo}...")
    if loader == "gemma_scope2":
        sae = load_gemma_scope2_sae(
            repo_id=sae_repo,
            layer=hook_layer,
            width=str(t_cfg.get("width", "16k")),
            l0=str(t_cfg.get("l0", "medium")),
            dtype=dtype,
        )
    elif loader == "chanind_matryoshka":
        sae = load_chanind_matryoshka_sae(
            layer=hook_layer,
            repo_id=sae_repo,
            variant=str(t_cfg.get("variant", "standard")),  # type: ignore[arg-type]
            dtype=dtype,
        )
    elif loader == "jbloom_gpt2":
        sae = load_jbloom_gpt2_sae(layer=hook_layer, dtype=dtype)
    else:
        raise ValueError(f"Unknown sae_loader={loader!r}")

    assert sae.apply_b_dec_to_input == bool(t_cfg["apply_b_dec_to_input"]), (
        f"apply_b_dec_to_input mismatch for {t_name}: got {sae.apply_b_dec_to_input}"
    )

    encoder = LLMTeacherSAEEncoder.from_pretrained(
        model_id,
        sae=sae,
        cpu_bf16=cpu_bf16,
        local_files_only=(model_id == "openai-community/gpt2"),
        num_threads=num_threads,
    )
    ds = extract_teacher_corpus_dataset(
        encoder,
        texts,
        teacher_name=t_name,
        model_id=model_id,
        sae_id=sae_repo,
        corpus_source=corpus_src,
        early_layer=early_layer,
        target_m=int(corpus_cfg["target_m"]),
        curation_n=int(corpus_cfg["curation_n"]),
        batch_size=int(corpus_cfg["batch_size"]),
        max_length=int(corpus_cfg["max_length"]),
        d_white=int(corpus_cfg["d_white"]),
        d_epi=int(corpus_cfg["d_epi"]),
        seed=int(corpus_cfg["seed"]),
    )
    ds.save(str(cache_path))
    with open(cache_meta_path, "w", encoding="utf-8") as mf:
        json.dump({"cache_fingerprint": cache_fp, "cache_config": cache_cfg_payload}, mf, indent=2)
    print(
        f"[{t_name}] Extracted & cached ({ds.metadata['extraction_wall_s']:.1f}s): "
        f"N={ds.num_points}, M={ds.num_concepts}, mean_active={ds.metadata['mean_concept_active_frac']:.3f}"
    )
    del encoder, sae
    gc.collect()
    return ds


def reread_stored_curves(summary_path: Path, out_dir: Path) -> Path:
    """Read forgetting at equal adaptation again from the curves in a stored ``summary.json``; nothing is trained.

    Writes ``matched_adaptation_readings.json`` (without the curves) and ``.md`` into ``out_dir`` and refuses to
    replace them.
    """
    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    json_path = out_dir / "matched_adaptation_readings.json"
    if json_path.exists():
        raise SystemExit(f"{json_path} exists; choose another folder")
    ma_cfg = stored["provenance"]["config"]["cfg"]["audit"]["matched_adaptation"]
    result: dict[str, Any] = {}
    lines = ["# Track 1: forgetting at equal adaptation, read again from stored curves", "", f"Seeds: `{stored['seeds']}`.", ""]
    for t_key, td in stored["teachers"].items():
        ma = td["stage2_controls"]["matched_adaptation"]
        if not ma:
            raise SystemExit(f"{summary_path} holds no curves for {t_key}; the run was made without --matched-adaptation")
        curves = {cond: cd["curves"] for cond, cd in ma["conditions"].items()}
        readings = matched_adaptation_readings(curves, [int(s) for s in td["seeds"]], ma_cfg)
        lines.extend(render_matched_adaptation_readings(readings, t_key))
        for cd in readings["conditions"].values():
            del cd["curves"]
        result[t_key] = readings
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    json_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 (Track 1) Weight-Space FER->UFR Showdown.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CFG_PATH))
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "synthetic_dry_run", "gpt2_dry_run", "gemma3_only", "gemma2_only", "algo_only"],
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override experiment.seeds.")
    parser.add_argument(
        "--matched-adaptation",
        action="store_true",
        help="Run the learning-rate x step-count forgetting sweep (sets audit.matched_adaptation.enabled).",
    )
    parser.add_argument(
        "--reread-curves",
        type=Path,
        default=None,
        help="Train nothing: read forgetting at equal adaptation again from the curves of this stored summary.json, into --output-dir.",
    )
    args = parser.parse_args()
    if args.reread_curves is not None:
        if args.output_dir is None:
            parser.error("--reread-curves needs --output-dir")
        print(f"Readings: {reread_stored_curves(args.reread_curves, Path(args.output_dir))}")
        return

    t_all = time.perf_counter()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        yaml_out = cfg.get("experiment", {}).get("output_dir")
        if yaml_out:
            p_out = Path(str(yaml_out))
            # YAML paths are repository-relative (llm_efe_picbreeder/outputs/...), as in phases 2 to 7.
            out_dir = p_out if p_out.is_absolute() else (REPO_ROOT / p_out)
        else:
            out_dir = DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"

    num_threads = int(cfg["experiment"].get("num_threads", 6))
    cpu_bf16 = bool(cfg["experiment"].get("cpu_bf16", True))
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    seeds = [int(s) for s in (args.seeds if args.seeds else cfg["experiment"]["seeds"])]
    if args.matched_adaptation:
        cfg.setdefault("audit", {}).setdefault("matched_adaptation", {})["enabled"] = True
    ma_cfg_chk = (cfg.get("audit", {}) or {}).get("matched_adaptation", {}) or {}
    if bool(ma_cfg_chk.get("enabled", False)):
        missing_ma = [k for k in ("lrs_adam", "lrs_sgd", "steps") if not ma_cfg_chk.get(k)]
        if missing_ma:
            raise ValueError(f"audit.matched_adaptation is enabled but {missing_ma} are not set in {args.config}")
    ev = cfg["evolution"]
    evo_cfg = Track1EvolutionConfig(
        total_eval_budget=int(ev["total_eval_budget"]),
        pop_size=int(ev["pop_size"]),
        num_parents=int(ev["num_parents"]),
        elitism=int(ev["elitism"]),
        lambda_epi=float(ev["lambda_epi"]),
        lambda_prag=float(ev["lambda_prag"]),
        boltzmann_beta=float(ev["boltzmann_beta"]),
        rff_dim=int(ev["rff_dim"]),
        sigma0_sq=float(ev["sigma0_sq"]),
        alpha_jit=float(ev["alpha_jit"]),
        dedup_cos_threshold=float(ev["dedup_cos_threshold"]),
        branch_interval=int(ev["branch_interval"]),
        branch_inject_count=int(ev["branch_inject_count"]),
        max_bursts=int(ev["max_bursts"]),
        min_burst_gen=int(ev["min_burst_gen"]),
        burst_cooldown=int(ev["burst_cooldown"]),
        burst_threshold=float(ev["burst_threshold"]),
        burst_generations=int(ev["burst_generations"]),
        burst_pop_size=int(ev["burst_pop_size"]),
        burst_num_parents=int(ev["burst_num_parents"]),
        burst_elitism=int(ev["burst_elitism"]),
        burst_lambda_prag=float(ev["burst_lambda_prag"]),
        burst_lambda_epi=float(ev["burst_lambda_epi"]),
        init_hidden_nodes=int(ev["init_hidden_nodes"]),
        init_sparse_inputs=int(ev["init_sparse_inputs"]),
        max_nodes=int(ev["max_nodes"]),
        max_conns=int(ev["max_conns"]),
    )
    top_k_elites = int(ev.get("top_k_elites", 2))
    audit_cfg = dict(cfg["audit"])

    teacher_results: dict[str, dict[str, Any]] = {}

    if args.mode == "synthetic_dry_run":
        dry_seeds = seeds[:2]
        dry_evo = Track1EvolutionConfig(
            total_eval_budget=2400,
            pop_size=48,
            max_bursts=2,
            min_burst_gen=10,
            burst_cooldown=10,
            burst_generations=10,
            burst_pop_size=24,
            rff_dim=256,
        )
        dry_audit = dict(audit_cfg, twin_steps=800, twin_polish_steps=400, sweep_num_sweeps=8, forgetting_steps=60, bootstrap_resamples=1000)
        ds_synth = make_synthetic_teacher_dataset(n_points=512, m_concepts=24, d_epi=32, seed=42)
        teacher_results[ds_synth.teacher_name] = run_benchmark_for_dataset(
            ds_synth, seeds=dry_seeds, evo_cfg=dry_evo, audit_cfg=dry_audit, top_k_elites=2
        )
        ds_algo, sym_perms = build_algo_symbol_dataset(modulus=17, d_epi=24, seed=42)
        teacher_results[ds_algo.teacher_name] = run_benchmark_for_dataset(
            ds_algo,
            seeds=dry_seeds,
            evo_cfg=dry_evo,
            audit_cfg=dry_audit,
            top_k_elites=2,
            symmetry_perms=sym_perms.as_list(),
        )
        seeds = dry_seeds

    elif args.mode == "gpt2_dry_run":
        dry_seeds = seeds[:2]
        dry_evo = Track1EvolutionConfig(
            total_eval_budget=3360,
            pop_size=48,
            max_bursts=2,
            min_burst_gen=12,
            burst_cooldown=12,
            burst_generations=20,
            burst_pop_size=24,
            rff_dim=256,
        )
        dry_audit = dict(audit_cfg, twin_steps=1200, twin_polish_steps=600, sweep_num_sweeps=10, forgetting_steps=80, bootstrap_resamples=2000)
        gpt2_cfg = dict(cfg)
        gpt2_cfg["corpus"] = dict(cfg["corpus"], n_docs=1024, curation_n=512, target_m=32)
        gpt2_cfg["teachers"] = {
            "gpt2_l8": {
                "teacher_name": "gpt2_l8_dryrun",
                "model_id": "openai-community/gpt2",
                "sae_loader": "jbloom_gpt2",
                "sae_repo_id": "jbloom/GPT2-Small-SAEs-Reformatted",
                "hook_layer": 8,
                "early_layer": 3,
                "apply_b_dec_to_input": True,
            }
        }
        ds_gpt2 = _load_or_extract_teacher(
            "gpt2_l8", gpt2_cfg, cache_dir, num_threads=num_threads, cpu_bf16=cpu_bf16, force_extract=args.force_extract
        )
        teacher_results[ds_gpt2.teacher_name] = run_benchmark_for_dataset(
            ds_gpt2, seeds=dry_seeds, evo_cfg=dry_evo, audit_cfg=dry_audit, top_k_elites=2
        )
        seeds = dry_seeds

    else:
        if args.mode in ("full", "gemma3_only"):
            ds_g3 = _load_or_extract_teacher(
                "primary_gemma3_1b", cfg, cache_dir, num_threads=num_threads, cpu_bf16=cpu_bf16, force_extract=args.force_extract
            )
            teacher_results[ds_g3.teacher_name] = run_benchmark_for_dataset(
                ds_g3, seeds=seeds, evo_cfg=evo_cfg, audit_cfg=audit_cfg, top_k_elites=top_k_elites
            )

        if args.mode in ("full", "gemma2_only"):
            ds_g2 = _load_or_extract_teacher(
                "crosscheck_gemma2_2b", cfg, cache_dir, num_threads=num_threads, cpu_bf16=cpu_bf16, force_extract=args.force_extract
            )
            teacher_results[ds_g2.teacher_name] = run_benchmark_for_dataset(
                ds_g2, seeds=seeds, evo_cfg=evo_cfg, audit_cfg=audit_cfg, top_k_elites=top_k_elites
            )

        if args.mode in ("full", "algo_only"):
            algo_cfg = cfg["teachers"]["algo_companion"]
            algo_evo = Track1EvolutionConfig(
                total_eval_budget=int(algo_cfg.get("total_eval_budget", 7200)),
                pop_size=48,
                num_parents=12,
                max_bursts=3,
                min_burst_gen=15,
                burst_cooldown=15,
                burst_threshold=0.04,
                burst_generations=30,
                burst_pop_size=24,
                rff_dim=256,
            )
            ds_algo, sym_perms = build_algo_symbol_dataset(
                modulus=int(algo_cfg.get("modulus", 17)),
                d_epi=int(algo_cfg.get("d_epi", 24)),
                seed=42,
            )
            teacher_results[ds_algo.teacher_name] = run_benchmark_for_dataset(
                ds_algo,
                seeds=seeds,
                evo_cfg=algo_evo,
                audit_cfg=audit_cfg,
                top_k_elites=int(algo_cfg.get("top_k_elites", 2)),
                symmetry_perms=sym_perms.as_list(),
            )

    figs = _plot_figures(teacher_results, fig_dir)
    verdict = _build_h4_verdict(teacher_results)

    mode_suffix = "" if args.mode == "full" else f"_{args.mode}"
    summary_json_path = out_dir / f"summary{mode_suffix}.json"
    summary_csv_path = out_dir / f"summary{mode_suffix}.csv"
    report_md_path = out_dir / f"PHASE1_TRACK1_REPORT{mode_suffix}.md"

    summary = {
        "phase": "phase1_track1_weight_space_ufr",
        "mode": args.mode,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seeds": seeds,
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
        "h4_verdict": verdict,
        "provenance": build_provenance(
            {"cfg": cfg, "mode": args.mode, "seeds": seeds, "matched_adaptation": bool(args.matched_adaptation)},
            repo_root=REPO_ROOT,
        ),
        "figures": figs,
        "artifacts": {
            "summary_json": _repo_rel_posix(summary_json_path),
            "summary_csv": _repo_rel_posix(summary_csv_path),
            "report_md": _repo_rel_posix(report_md_path),
        },
        "teachers": teacher_results,
    }

    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_summary_csv(teacher_results, summary_csv_path)
    _write_markdown_report(summary, report_md_path)

    print(f"\n=== Phase 1 Track 1 Complete ({summary['total_wall_time_s']:.1f}s) ===")
    print(f"Verdict: {verdict['status']}")
    print(f"Report:  {_repo_rel_posix(report_md_path)}")
    print(f"JSON:    {_repo_rel_posix(summary_json_path)}")
    print(f"CSV:     {_repo_rel_posix(summary_csv_path)}")
    print(f"Figures: {figs['ufr_showdown']} | {figs['forgetting_flip']}")


if __name__ == "__main__":
    main()

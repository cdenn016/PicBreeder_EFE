"""Phase 10E Controlled Multi-Seed Ablation: Isolating BALD Epistemic Value & EoT Pragmatic Hardening.

Runs a matched 3-regime x N-seed (default 5 seeds: [42, 137, 256, 512, 1024]) x
200-generation controlled ablation on CPU (ViT-B/32, 112x112, pop_size=48, M=12,
HSV, cpu_bf16=True, jitter_views=1) on the exact same 64-concept
MultiNicheBranchingArchive:

  1. control_a_no_bald : lambda_epi=0.0, lambda_prag=1.0, use_eot=True,  gamma_amb=50.0
     (64-concept Innovation-Engines / MAP-Elites branching baseline without BALD;
      benefits from Wave 3 8x DINOv2 population-skip fast path)
  2. control_b_no_eot  : lambda_epi=1.0, lambda_prag=1.0, use_eot=False, gamma_amb=0.0
     (BALD + 64-concept branching without EoT pragmatic hardening;
      benefits from Wave 3 2x single-view CLIP fast path)
  3. full_eot_efe      : lambda_epi=1.0, lambda_prag=1.0, use_eot=True,  gamma_amb=50.0
     (Full Phase 10 EoT-Hardened Semantic EFE + Multi-Niche Branching)

All 3 regimes are evaluated uniformly at completion using:
  - The exact same 2-view EoT evaluator (jitter_views=1, gamma_amb=50.0)
  - Out-of-sample 5-view EoT spatial-jitter stress test (jitter_views=5)
  - Multi-scale native CPPN resolution invariance audit (64x64, 112x112, 224x224)
  - Detail-aware anti-silhouette EoT critic (u_detail_eot) & raw Top-1 exploit ratios
  - Top-8 visual clone clustering (DINOv2 & CLIP pairwise similarity / connected components)
  - DINOv2 & CLIP archive eRank / KoLeo, late revisit rate, and CPPN complexity
  - Kumar-exact Phase 8 LayerizedCPPN UFR audit on Top-3 diverse elites per run
    (15 elites per regime across 5 seeds, 45 total)

Outputs saved into --output-dir (default outputs/paper1/phase10_ablation_5seed/):
  - <regime>/seed_<seed>/ (checkpoints, metrics.jsonl, summary.json, uniform_eval.json)
  - summary.json & summary.csv (per-run + N-seed mean +/- std + paired win counts,
    exact two-sided sign-flip permutation p-values, and paired Student-t 95% intervals)
  - phase10_ablation_curves.png (4-panel publication figure with N-seed mean +/- 1 SD)
  - phase10_ablation_showcases_seed42.png (3-row x 8-col 256x256 elite comparison)

All saved paths are strictly repo-relative POSIX paths.

Usage:
    python scripts/run_phase10_ablation.py --seeds 42 137 256 512 1024 --generations 200 \
        --output-dir outputs/paper1/phase10_ablation_5seed --num-threads 3 --resume
"""

from __future__ import annotations

import os
import sys


def _preconfigure_thread_env(argv: list[str]) -> int | None:
    """Pin BLAS/OpenMP thread environment variables BEFORE importing numpy/torch."""
    requested: int | None = None
    for idx, tok in enumerate(argv):
        if tok in ("--num-threads", "--threads") and idx + 1 < len(argv):
            try:
                requested = int(argv[idx + 1])
            except ValueError:
                requested = None
        elif tok.startswith("--num-threads=") or tok.startswith("--threads="):
            try:
                requested = int(tok.split("=", 1)[1])
            except ValueError:
                requested = None

    if requested is not None and requested > 0:
        t_str = str(requested)
        os.environ["OMP_NUM_THREADS"] = t_str
        os.environ["MKL_NUM_THREADS"] = t_str
        os.environ["OPENBLAS_NUM_THREADS"] = t_str
        os.environ["NUMEXPR_NUM_THREADS"] = t_str
    else:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "3")
    return requested


_PRECONFIGURED_THREADS = _preconfigure_thread_env(sys.argv[1:])

import argparse
import copy
import csv
import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import CPPNConfig, ExperimentConfig, load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import effective_rank
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.provenance import json_sha256
from efe_picbreeder.stats import paired_t_interval, sign_flip_pvalues
from efe_picbreeder.diagnostics.semantic_emergence import (
    audit_genome_kumar_ufr,
)
from efe_picbreeder.encoder import MultiBackboneEncoder
from efe_picbreeder.encoder.base import encode_views_at_offsets, heldout_jitter_offsets
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.seeds import add_seed_preset_argument
from efe_picbreeder.engine.branching_archive import (
    BranchingEvolutionRunner,
    MultiNicheBranchingArchive,
    NicheEntry,
)
from efe_picbreeder.engine.exaptation import DetailAwareEoTCritic
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticEfeObserver,
    compute_broad_log_odds,
    compute_eot_pragmatic_utility,
    encode_clip_text_prototypes,
    get_clip_text_encoder_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFORM_EVAL_SCHEMA_VERSION = 2
DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)

# C6: the 2-view survival metrics reuse the EoT arms' admission views (0,0) and (s,s), so they are
# in-sample for those arms. The held-out metrics use offsets disjoint from every canonical offset.
METRIC_SCOPE_NOTES: dict[str, str] = {
    "uniform_eot_positive_elite_frac": "in-sample: admission views (0,0),(s,s) of the EoT arms",
    "archive_2v_false_positive_rate": "in-sample: admission views (0,0),(s,s) of the EoT arms",
    "insample_2v_survival_frac": "in-sample alias of uniform_eot_positive_elite_frac",
    "heldout_view_pos_elite_frac": "held-out: seeded offsets disjoint from admission and 5-view stress offsets",
    "heldout_view_false_positive_rate": "held-out: 1 - heldout_view_pos_elite_frac",
}


@dataclass(frozen=True)
class AblationRegime:
    key: str
    short_label: str
    display_label: str
    lambda_epi: float
    lambda_prag: float
    use_eot: bool
    gamma_amb: float
    color: str
    marker: str


REGIMES: tuple[AblationRegime, ...] = (
    AblationRegime(
        key="control_a_no_bald",
        short_label="Control A (No BALD)",
        display_label="Control A: No BALD (MAP-Elites + EoT)",
        lambda_epi=0.0,
        lambda_prag=1.0,
        use_eot=True,
        gamma_amb=50.0,
        color="#d97706",  # amber
        marker="s",
    ),
    AblationRegime(
        key="control_b_no_eot",
        short_label="Control B (No EoT)",
        display_label="Control B: No EoT (BALD + Single-View)",
        lambda_epi=1.0,
        lambda_prag=1.0,
        use_eot=False,
        gamma_amb=0.0,
        color="#2563eb",  # blue
        marker="^",
    ),
    AblationRegime(
        key="full_eot_efe",
        short_label="Full EoT-EFE",
        display_label="Full EoT-EFE (BALD + EoT + Branching)",
        lambda_epi=1.0,
        lambda_prag=1.0,
        use_eot=True,
        gamma_amb=50.0,
        color="#059669",  # emerald
        marker="o",
    ),
)

REGIME_BY_KEY: dict[str, AblationRegime] = {r.key: r for r in REGIMES}


def _to_repo_rel_posix(path: Path | str) -> str:
    """Convert any path inside REPO_ROOT to a clean repo-relative POSIX path."""
    p = Path(path)
    try:
        resolved = p.resolve() if not p.is_absolute() else p.resolve()
        rel = resolved.relative_to(REPO_ROOT.resolve())
        return rel.as_posix()
    except ValueError:
        return p.as_posix()


def _sanitize_run_json_paths(
    run_dir: Path,
    config_fingerprint: str | None = None,
) -> None:
    """Ensure per-seed summary.json and config.json contain only repo-relative POSIX paths."""
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            changed = False
            if "output_dir" in data and data["output_dir"] is not None:
                rel_out = _to_repo_rel_posix(run_dir)
                if data["output_dir"] != rel_out:
                    data["output_dir"] = rel_out
                    changed = True
            if data.get("showcase_path"):
                rel_sc = _to_repo_rel_posix(data["showcase_path"])
                if data["showcase_path"] != rel_sc:
                    data["showcase_path"] = rel_sc
                    changed = True
            if config_fingerprint is not None and data.get("config_fingerprint") != config_fingerprint:
                data["config_fingerprint"] = config_fingerprint
                changed = True
            if changed:
                summary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            diag = cfg_data.get("diagnostics")
            if isinstance(diag, dict) and diag.get("output_dir"):
                rel_diag = _to_repo_rel_posix(diag["output_dir"])
                if diag["output_dir"] != rel_diag:
                    diag["output_dir"] = rel_diag
                    cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        except Exception:
            pass


def _canonicalize_for_renderer(genome: Genome) -> Genome:
    """Merge duplicate enabled (in_id, out_id) edges additively to match CPPNRenderer and LayerizedCPPN."""
    g = genome.clone()
    sum_weight_for_pair: dict[tuple[int, int], float] = {}
    last_innov_for_pair: dict[tuple[int, int], int] = {}
    for innov_id, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            sum_weight_for_pair[pair] = sum_weight_for_pair.get(pair, 0.0) + float(conn.weight)
            last_innov_for_pair[pair] = innov_id
    for innov_id, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            if last_innov_for_pair.get(pair) == innov_id:
                conn.weight = sum_weight_for_pair[pair]
            else:
                conn.enabled = False
    return g


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _find_latest_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted((run_dir / "checkpoints").glob("gen_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {_to_repo_rel_posix(run_dir / 'checkpoints')}")
    return ckpts[-1]


def _parse_dual_backbone_models(model_name: str) -> tuple[str, str]:
    """Parse ``dinov2+clip`` dual-backbone specification from ``EncoderConfig.model_name``."""
    raw = str(model_name or "").strip()
    if "+" in raw:
        dino_name, clip_name = raw.split("+", 1)
        return (
            dino_name.strip() or "facebook/dinov2-small",
            clip_name.strip() or "openai/clip-vit-base-patch32",
        )
    if "clip" in raw.lower():
        return "facebook/dinov2-small", raw
    return raw or "facebook/dinov2-small", "openai/clip-vit-base-patch32"


def _compute_run_config_fingerprint(
    cfg: ExperimentConfig,
    regime: AblationRegime,
    bar_elite_copies: bool = False,
) -> str:
    """Canonical SHA-256 fingerprint of effective evolution/regime hyperparameters.

    ``bar_elite_copies`` enters only when it is set, so the fingerprints of stored runs do not change.
    """
    cfg_dict = cfg.to_dict()
    # Exclude non-algorithmic runtime/path fields so moving output dirs or switching device doesn't invalidate.
    cfg_dict.pop("diagnostics", None)
    if isinstance(cfg_dict.get("evolution"), dict):
        cfg_dict["evolution"].pop("device", None)
    payload = {
        "schema_version": UNIFORM_EVAL_SCHEMA_VERSION,
        "cfg": cfg_dict,
        "regime": {
            "key": regime.key,
            "lambda_epi": float(regime.lambda_epi),
            "lambda_prag": float(regime.lambda_prag),
            "use_eot": bool(regime.use_eot),
            "gamma_amb": float(regime.gamma_amb),
        },
    }
    if bar_elite_copies:
        payload["bar_elite_copies"] = True
    return json_sha256(payload, compact=True)


def check_output_dir(output_dir: Path, bar_elite_copies: bool) -> None:
    """Refuse to mix runs with and without the elite-copy bar in one folder, since stale runs are overwritten."""
    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        return
    stored = json.loads(summary_path.read_text(encoding="utf-8")).get("protocol", {}).get("bar_elite_copies", False)
    if bool(stored) != bool(bar_elite_copies):
        raise SystemExit(
            f"{output_dir} holds runs with bar_elite_copies={bool(stored)}; choose another --output-dir for "
            f"bar_elite_copies={bool(bar_elite_copies)}."
        )


def _is_run_complete(
    run_dir: Path,
    target_generations: int,
    expected_fingerprint: str | None = None,
) -> bool:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return False
    ckpts = list((run_dir / "checkpoints").glob("gen_*.pt"))
    if not ckpts:
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        final_gen = int(summary.get("final_metrics", {}).get("gen", -1))
        if not (int(summary.get("generations", 0)) >= target_generations and final_gen >= target_generations - 1):
            return False
        if expected_fingerprint is not None:
            saved_fp = summary.get("config_fingerprint")
            if saved_fp != expected_fingerprint:
                return False
        return True
    except Exception:
        return False


def _cppn_cfg_from_ckpt(ckpt: dict[str, Any], **overrides: Any) -> CPPNConfig:
    raw = ckpt.get("config", {}).get("cppn", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid}
    if "color_mode" not in filtered:
        filtered["color_mode"] = "hsv"
    if "init_hidden_nodes" not in filtered:
        filtered["init_hidden_nodes"] = 2
    filtered.update(overrides)
    return CPPNConfig(**filtered)


def _build_run_config(
    base_cfg: ExperimentConfig,
    generations: int | None,
    seed: int,
    device: str = "auto",
) -> ExperimentConfig:
    """Build per-seed ExperimentConfig while honoring all fields loaded from ``--config``."""
    cfg = copy.deepcopy(base_cfg)
    if generations is not None:
        cfg.evolution.generations = int(generations)
    cfg.evolution.seed = int(seed)
    cfg.evolution.device = str(device)
    if not cfg.encoder.backend:
        cfg.encoder.backend = "dinov2_clip"
    if not cfg.encoder.model_name:
        cfg.encoder.model_name = "facebook/dinov2-small+openai/clip-vit-base-patch32"
    return cfg


def _count_connected_components(sim_matrix: np.ndarray, threshold: float) -> int:
    """Count connected components in an undirected similarity graph (edge iff sim >= threshold)."""
    n = int(sim_matrix.shape[0])
    if n == 0:
        return 0
    adj = sim_matrix >= float(threshold)
    visited = [False] * n
    comps = 0
    for i in range(n):
        if not visited[i]:
            comps += 1
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                for v in range(n):
                    if adj[u, v] and not visited[v]:
                        visited[v] = True
                        stack.append(v)
    return comps


@torch.no_grad()
def _uniform_clip_eot_eval(
    genomes: Sequence[Genome],
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    jitter_views: int = 1,
    max_shift_px: float = 1.0,
    tau: float = 20.0,
    gamma_amb: float = 50.0,
    batch_size: int = 32,
    return_views_and_images: bool = False,
) -> dict[str, Any]:
    """Evaluate a list of genomes uniformly under exact CLIP EoT (and single-view view-0)."""
    if not genomes:
        out: dict[str, Any] = {
            "eot_margin": [],
            "single_margin": [],
            "u_eot": [],
            "u_mean": [],
            "u_var": [],
            "best_concept_idx": [],
            "best_concept_labels": [],
            "clip_embeds": torch.empty((0, encoder.clip_dim)),
        }
        if return_views_and_images:
            out["clip_views"] = torch.empty((0, jitter_views + 1, encoder.clip_dim))
            out["images_112"] = torch.empty((0, 3, 112, 112))
        return out

    eot_margins: list[float] = []
    single_margins: list[float] = []
    u_eots: list[float] = []
    u_means: list[float] = []
    u_vars: list[float] = []
    best_idxs: list[int] = []
    clip_embs_list: list[torch.Tensor] = []
    clip_views_list: list[torch.Tensor] = []
    images_list: list[torch.Tensor] = []

    for start in range(0, len(genomes), batch_size):
        chunk = list(genomes[start : start + batch_size])
        imgs = renderer.render_batch(chunk, render_size=112)
        enc_clip = encoder.clip.encode_with_jitter(
            imgs,
            num_views=jitter_views,
            max_shift_px=max_shift_px,
        )
        views = enc_clip.view_embeddings
        if views is None:
            views = enc_clip.embeddings.unsqueeze(1)
        views = F.normalize(views.float(), p=2, dim=-1, eps=1e-12)

        eot = compute_eot_pragmatic_utility(
            clip_view_embeds=views,
            object_text_embeds=obj_embeds,
            abstract_text_embeds=abs_embeds,
            tau=tau,
            gamma_amb=gamma_amb,
        )
        eot_margins.extend(eot["eot_margin"].detach().float().cpu().tolist())
        single_margins.extend(eot["margin_views"][:, 0].detach().float().cpu().tolist())
        u_eots.extend(eot["u_eot"].detach().float().cpu().tolist())
        u_means.extend(eot["u_mean"].detach().float().cpu().tolist())
        u_vars.extend(eot["u_var"].detach().float().cpu().tolist())
        best_idxs.extend([int(i) for i in eot["best_obj_idx"].detach().cpu().tolist()])
        clip_embs_list.append(views[:, 0, :].detach().float().cpu())
        if return_views_and_images:
            clip_views_list.append(views.detach().float().cpu())
            images_list.append(imgs.detach().float().cpu())

    labels = [CONCRETE_CONCEPT_LABELS_64[i] for i in best_idxs]
    result: dict[str, Any] = {
        "eot_margin": eot_margins,
        "single_margin": single_margins,
        "u_eot": u_eots,
        "u_mean": u_means,
        "u_var": u_vars,
        "best_concept_idx": best_idxs,
        "best_concept_labels": labels,
        "clip_embeds": torch.cat(clip_embs_list, dim=0),
    }
    if return_views_and_images:
        result["clip_views"] = torch.cat(clip_views_list, dim=0)
        result["images_112"] = torch.cat(images_list, dim=0)
    return result


@torch.no_grad()
def _uniform_multiscale_clip_eval(
    genomes: Sequence[Genome],
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    render_sizes: Sequence[int] = (64, 224),
    tau: float = 20.0,
    batch_size: int = 32,
) -> dict[int, list[float]]:
    """Evaluate single-view CLIP objectness margin across native CPPN render resolutions."""
    margins_by_size: dict[int, list[float]] = {int(sz): [] for sz in render_sizes}
    if not genomes:
        return margins_by_size
    for sz in render_sizes:
        sz_int = int(sz)
        for start in range(0, len(genomes), batch_size):
            chunk = list(genomes[start : start + batch_size])
            imgs = renderer.render_batch(chunk, render_size=sz_int)
            z_clip = F.normalize(encoder.clip.encode(imgs).float(), p=2, dim=-1, eps=1e-12)
            out = compute_broad_log_odds(
                z_clip=z_clip,
                object_text_embeds=obj_embeds,
                abstract_text_embeds=abs_embeds,
                tau=tau,
            )
            margins_by_size[sz_int].extend(out["margin"].detach().float().cpu().tolist())
    return margins_by_size


@torch.no_grad()
def _score_detail_critic_per_item(
    concept_labels: Sequence[str],
    clip_views: torch.Tensor,
    images_112: torch.Tensor,
    critic_cache: dict[str, DetailAwareEoTCritic],
    text_cache: Any,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    gamma_amb: float = 50.0,
    device: torch.device | str = "cpu",
) -> dict[str, list[float]]:
    """Evaluate each elite under its assigned concept's DetailAwareEoTCritic (u_detail_eot)."""
    n = len(concept_labels)
    if n == 0:
        return {"u_detail_eot": [], "raw_detail_margin": [], "visibility_reg": []}

    u_detail = [0.0] * n
    raw_detail = [0.0] * n
    vis_reg = [0.0] * n

    # Group indices by concept label for batched critic scoring
    by_concept: dict[str, list[int]] = {}
    for idx, label in enumerate(concept_labels):
        by_concept.setdefault(str(label), []).append(idx)

    for label, idxs in by_concept.items():
        critic = critic_cache.get(label)
        if critic is None:
            critic = DetailAwareEoTCritic.from_clip(
                target_concept=label,
                model_name=clip_model_name,
                device=device,
                text_cache=text_cache,
                gamma_amb=gamma_amb,
            )
            critic_cache[label] = critic
        idx_t = torch.tensor(idxs, dtype=torch.long)
        out = critic.score_clip_views(
            clip_view_embeds=clip_views[idx_t],
            images=images_112[idx_t],
        )
        ud_vals = out.u_detail_eot.detach().float().cpu().tolist()
        rd_vals = out.raw_detail_margin.detach().float().cpu().tolist()
        vr_vals = out.visibility_reg.detach().float().cpu().tolist()
        for local_i, global_i in enumerate(idxs):
            u_detail[global_i] = float(ud_vals[local_i])
            raw_detail[global_i] = float(rd_vals[local_i])
            vis_reg[global_i] = float(vr_vals[local_i])

    return {
        "u_detail_eot": u_detail,
        "raw_detail_margin": raw_detail,
        "visibility_reg": vis_reg,
    }


@torch.no_grad()
def _heldout_view_clip_eot_eval(
    genomes: Sequence[Genome],
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    offsets: Sequence[tuple[float, float]],
    tau: float = 20.0,
    gamma_amb: float = 50.0,
    batch_size: int = 32,
) -> dict[str, list[Any]]:
    """CLIP EoT margin of each genome over held-out view ``offsets`` only (no admission view)."""
    out: dict[str, list[Any]] = {"eot_margin": [], "u_var": [], "best_concept_labels": []}
    for start in range(0, len(genomes), batch_size):
        chunk = list(genomes[start : start + batch_size])
        imgs = renderer.render_batch(chunk, render_size=112)
        enc = encode_views_at_offsets(encoder.clip, imgs, offsets)
        views = F.normalize(enc.view_embeddings.float(), p=2, dim=-1, eps=1e-12)  # (B, V, d)
        eot = compute_eot_pragmatic_utility(
            clip_view_embeds=views,
            object_text_embeds=obj_embeds,
            abstract_text_embeds=abs_embeds,
            tau=tau,
            gamma_amb=gamma_amb,
        )
        out["eot_margin"].extend(eot["eot_margin"].detach().float().cpu().tolist())
        out["u_var"].extend(eot["u_var"].detach().float().cpu().tolist())
        out["best_concept_labels"].extend(
            CONCRETE_CONCEPT_LABELS_64[int(i)] for i in eot["best_obj_idx"].detach().cpu().tolist()
        )
    return out


@torch.no_grad()
def evaluate_run_uniformly(
    regime: AblationRegime,
    seed: int,
    run_dir: Path,
    encoder: MultiBackboneEncoder,
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    critic_cache: dict[str, DetailAwareEoTCritic],
    text_cache: Any,
    ufr_sweeps: int = 16,
    force_reval: bool = False,
    device: torch.device | str = "cpu",
    clip_model_name: str | None = None,
    heldout_offsets: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Run uniform 2-view EoT, 5-view EoT, multi-scale, u_detail_eot, clone & Kumar UFR audits.

    With ``heldout_offsets`` the EoT survival is also measured on views disjoint from the admission
    views (``heldout_view_*`` metrics); the 2-view metrics stay and are labelled in-sample.
    """
    heldout_key = [[float(dx), float(dy)] for dx, dy in heldout_offsets] if heldout_offsets else None
    resolved_clip_model = str(
        clip_model_name
        or getattr(encoder, "clip_model_name", "openai/clip-vit-base-patch32")
    )
    ckpt_path = _find_latest_checkpoint(run_dir)
    ckpt_stat = ckpt_path.stat()
    eval_path = run_dir / "uniform_eval.json"
    if eval_path.exists() and not force_reval:
        try:
            cached = json.loads(eval_path.read_text(encoding="utf-8"))
            if (
                cached.get("schema_version") == UNIFORM_EVAL_SCHEMA_VERSION
                and len(cached.get("top3_ufr_audits", [])) >= 1
                and cached.get("ckpt_name") == ckpt_path.name
                and cached.get("ckpt_mtime_ns") == int(ckpt_stat.st_mtime_ns)
                and cached.get("ckpt_size") == int(ckpt_stat.st_size)
                and cached.get("ufr_sweeps") == int(ufr_sweeps)
                and cached.get("clip_model_name") == resolved_clip_model
                and cached.get("heldout_view_offsets") == heldout_key
            ):
                print(f"  [cached uniform eval] {regime.key} seed={seed}", flush=True)
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")

    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])

    cppn_cfg = _cppn_cfg_from_ckpt(ckpt)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    # 1. Collect all unique archived niche elites (+ frontier fallback for Top-8/Top-3 if sparse)
    niche_entries: list[NicheEntry] = []
    seen_niche_ids: set[int] = set()
    for bucket in archive.niches.values():
        for entry in bucket:
            if entry.genome.genome_id not in seen_niche_ids:
                niche_entries.append(entry)
                seen_niche_ids.add(entry.genome.genome_id)

    frontier_entries: list[NicheEntry] = [
        e for e in archive.frontier_pool if e.genome.genome_id not in seen_niche_ids
    ]

    all_eval_entries = niche_entries + frontier_entries
    all_eval_genomes = [e.genome for e in all_eval_entries]

    # Uniform 2-view EoT evaluation (identical to Phase 10 standard EoT: jitter_views=1, gamma_amb=50)
    ev2 = _uniform_clip_eot_eval(
        genomes=all_eval_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        jitter_views=1,
        max_shift_px=1.0,
        tau=20.0,
        gamma_amb=50.0,
        return_views_and_images=True,
    )
    # Uniform 5-view EoT stress test (base + 4 diagonal subpixel shifts, gamma_amb=50)
    ev5 = _uniform_clip_eot_eval(
        genomes=all_eval_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        jitter_views=5,
        max_shift_px=1.0,
        tau=20.0,
        gamma_amb=50.0,
        return_views_and_images=False,
    )
    # Uniform Multi-Scale resolution audit (native 64x64 and 224x224 vs 112x112 single-view)
    ev_ms = _uniform_multiscale_clip_eval(
        genomes=all_eval_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        render_sizes=(64, 224),
        tau=20.0,
    )
    # Detail-aware anti-silhouette EoT critic (u_detail_eot) on each elite's uniform concept label
    ev_detail = _score_detail_critic_per_item(
        concept_labels=ev2["best_concept_labels"],
        clip_views=ev2["clip_views"],
        images_112=ev2["images_112"],
        critic_cache=critic_cache,
        text_cache=text_cache,
        clip_model_name=resolved_clip_model,
        gamma_amb=50.0,
        device=device,
    )

    ev_ho = (
        _heldout_view_clip_eot_eval(
            genomes=all_eval_genomes,
            renderer=renderer,
            encoder=encoder,
            obj_embeds=obj_embeds,
            abs_embeds=abs_embeds,
            offsets=heldout_offsets,
            tau=20.0,
            gamma_amb=50.0,
        )
        if heldout_offsets
        else None
    )

    n_niche = len(niche_entries)
    evaluated_items: list[dict[str, Any]] = []
    for idx, entry in enumerate(all_eval_entries):
        g = entry.genome
        m112 = float(ev2["single_margin"][idx])
        m64 = float(ev_ms[64][idx])
        m224 = float(ev_ms[224][idx])
        ms_mean = (m64 + m112 + m224) / 3.0
        ms_worst_other = min(m64, m224)
        ms_min = min(m64, m112, m224)
        evaluated_items.append(
            {
                "idx": idx,
                "genome_id": int(g.genome_id),
                "source": "niche" if idx < n_niche else "frontier",
                "raw_concept_label": str(entry.concept_label),
                "raw_margin": float(entry.eot_margin),
                "generation": int(entry.generation),
                "num_nodes": int(len(g.nodes)),
                "num_hidden_nodes": int(len(g.hidden_ids())),
                "num_conns": int(len(g.enabled_connections())),
                "max_depth": int(g.max_depth),
                "uniform_concept_label": ev2["best_concept_labels"][idx],
                "uniform_eot_margin": float(ev2["eot_margin"][idx]),
                "uniform_single_margin": m112,
                "uniform_u_eot": float(ev2["u_eot"][idx]),
                "uniform_u_mean": float(ev2["u_mean"][idx]),
                "uniform_u_var": float(ev2["u_var"][idx]),
                "margin_drop_2view": float(m112 - ev2["eot_margin"][idx]),
                "stress_5view_eot_margin": float(ev5["eot_margin"][idx]),
                "stress_5view_u_eot": float(ev5["u_eot"][idx]),
                "stress_5view_u_var": float(ev5["u_var"][idx]),
                "stress_5view_concept_label": ev5["best_concept_labels"][idx],
                "stress_5view_margin_drop": float(m112 - ev5["eot_margin"][idx]),
                "multiscale_margin_64": m64,
                "multiscale_margin_224": m224,
                "multiscale_min_margin": ms_min,
                "multiscale_drop_mean": float(m112 - ms_mean),
                "multiscale_drop_worst": float(m112 - ms_worst_other),
                "u_detail_eot": float(ev_detail["u_detail_eot"][idx]),
                "raw_detail_margin": float(ev_detail["raw_detail_margin"][idx]),
                "visibility_reg": float(ev_detail["visibility_reg"][idx]),
            }
        )
        if ev_ho is not None:
            evaluated_items[-1]["heldout_view_eot_margin"] = float(ev_ho["eot_margin"][idx])
            evaluated_items[-1]["heldout_view_u_var"] = float(ev_ho["u_var"][idx])
            evaluated_items[-1]["heldout_view_concept_label"] = ev_ho["best_concept_labels"][idx]

    niche_items = evaluated_items[:n_niche]

    # Build uniform EoT-verified niche map (best elite per concept with uniform_eot_margin > 0)
    uniform_niches_2v: dict[str, dict[str, Any]] = {}
    uniform_niches_5v: dict[str, dict[str, Any]] = {}
    for item in evaluated_items:
        if item["uniform_eot_margin"] > 0.0:
            c = item["uniform_concept_label"]
            if c not in uniform_niches_2v or (
                item["uniform_eot_margin"],
                item["uniform_u_eot"],
            ) > (
                uniform_niches_2v[c]["uniform_eot_margin"],
                uniform_niches_2v[c]["uniform_u_eot"],
            ):
                uniform_niches_2v[c] = item
        if item["stress_5view_eot_margin"] > 0.0:
            c5 = item["stress_5view_concept_label"]
            if c5 not in uniform_niches_5v or (
                item["stress_5view_eot_margin"],
                item["stress_5view_u_eot"],
            ) > (
                uniform_niches_5v[c5]["stress_5view_eot_margin"],
                uniform_niches_5v[c5]["stress_5view_u_eot"],
            ):
                uniform_niches_5v[c5] = item

    # Select Top-8 diverse elites ranked strictly by uniform 2-view EoT margin (distinct concepts first)
    top_diverse: list[dict[str, Any]] = []
    used_gids: set[int] = set()
    for item in sorted(
        uniform_niches_2v.values(),
        key=lambda d: (d["uniform_eot_margin"], d["uniform_u_eot"]),
        reverse=True,
    ):
        top_diverse.append(item)
        used_gids.add(item["genome_id"])
    # Supplement if fewer than 8 positive niches
    if len(top_diverse) < 8:
        for item in sorted(
            evaluated_items,
            key=lambda d: (d["uniform_eot_margin"], d["uniform_u_eot"]),
            reverse=True,
        ):
            if len(top_diverse) >= 8:
                break
            if item["genome_id"] not in used_gids:
                top_diverse.append(item)
                used_gids.add(item["genome_id"])

    top8_items = top_diverse[:8]

    # Top-8 Visual Clone Collapse & Diversity Quantification (DINOv2 & CLIP space)
    top8_idxs = [d["idx"] for d in top8_items]
    if len(top8_idxs) >= 2:
        top8_imgs = ev2["images_112"][top8_idxs].to(device)
        top8_dino = F.normalize(
            encoder.dinov2.encode(top8_imgs).detach().float().cpu(), p=2, dim=-1, eps=1e-12
        )
        top8_clip = F.normalize(ev2["clip_embeds"][top8_idxs].float(), p=2, dim=-1, eps=1e-12)
        sim_d = (top8_dino @ top8_dino.T).numpy()
        sim_c = (top8_clip @ top8_clip.T).numpy()
        tri_mask = np.triu(np.ones((len(top8_idxs), len(top8_idxs)), dtype=bool), k=1)
        top8_unique_visual_clusters = int(_count_connected_components(sim_d, 0.70))
        top8_visual_clone_count = int(len(top8_idxs) - top8_unique_visual_clusters)
        top8_unique_dino_080 = int(_count_connected_components(sim_d, 0.80))
        top8_unique_dino_085 = int(_count_connected_components(sim_d, 0.85))
        top8_unique_clip_090 = int(_count_connected_components(sim_c, 0.90))
        top8_mean_pairwise_dino_cos = float(sim_d[tri_mask].mean())
        top8_max_pairwise_dino_cos = float(sim_d[tri_mask].max())
        top8_mean_pairwise_clip_cos = float(sim_c[tri_mask].mean())
        top8_dino_erank = float(effective_rank(top8_dino))
        top8_clip_erank = float(effective_rank(top8_clip))
    else:
        top8_unique_visual_clusters = len(top8_idxs)
        top8_visual_clone_count = 0
        top8_unique_dino_080 = len(top8_idxs)
        top8_unique_dino_085 = len(top8_idxs)
        top8_unique_clip_090 = len(top8_idxs)
        top8_mean_pairwise_dino_cos = 0.0
        top8_max_pairwise_dino_cos = 0.0
        top8_mean_pairwise_clip_cos = 0.0
        top8_dino_erank = 0.0
        top8_clip_erank = 0.0

    # Raw Top-1 Exploit Ratios (highest raw single-view margin elite in archive)
    pool_for_top1 = niche_items if niche_items else evaluated_items
    if pool_for_top1:
        raw_top1 = max(pool_for_top1, key=lambda d: d["uniform_single_margin"])
        raw_top1_single = float(raw_top1["uniform_single_margin"])
        raw_top1_eot2 = float(raw_top1["uniform_eot_margin"])
        raw_top1_eot5 = float(raw_top1["stress_5view_eot_margin"])
        raw_top1_ms_drop = float(raw_top1["multiscale_drop_worst"])
        raw_top1_u_detail = float(raw_top1["u_detail_eot"])
        denom = max(abs(raw_top1_single), 1e-8)
        raw_top1_exploit_ratio_2v = float((raw_top1_single - raw_top1_eot2) / denom)
        raw_top1_exploit_ratio_5v = float((raw_top1_single - raw_top1_eot5) / denom)
        raw_top1_exploit_ratio_ms = float(raw_top1_ms_drop / denom)
        raw_top1_detail_exploit_flag = 1.0 if raw_top1_u_detail <= 0.0 else 0.0
    else:
        raw_top1_single = 0.0
        raw_top1_eot2 = 0.0
        raw_top1_eot5 = 0.0
        raw_top1_u_detail = 0.0
        raw_top1_exploit_ratio_2v = 0.0
        raw_top1_exploit_ratio_5v = 0.0
        raw_top1_exploit_ratio_ms = 0.0
        raw_top1_detail_exploit_flag = 0.0

    # Select Top-3 diverse elites for Kumar-exact LayerizedCPPN UFR audit
    # Prefer distinct concepts with >=1 hidden node so LayerizedCPPN has hidden layers to audit
    top3_candidates = [d for d in top_diverse if d["num_hidden_nodes"] >= 1]
    if len(top3_candidates) < 3:
        for d in top_diverse:
            if d not in top3_candidates:
                top3_candidates.append(d)
    top3_items = top3_candidates[:3]

    # Niche-elite DINOv2 & CLIP eRank across top-1 elite of each uniform-EoT niche
    niche_top_idxs = [d["idx"] for d in uniform_niches_2v.values()]
    if len(niche_top_idxs) >= 2:
        niche_top_imgs = ev2["images_112"][niche_top_idxs].to(device)
        niche_top_dino = encoder.dinov2.encode(niche_top_imgs).detach().float().cpu()
        niche_top_clip = ev2["clip_embeds"][niche_top_idxs]
        niche_elites_dino_erank = float(effective_rank(niche_top_dino))
        niche_elites_clip_erank = float(effective_rank(niche_top_clip))
    else:
        niche_elites_dino_erank = 0.0
        niche_elites_clip_erank = 0.0

    # 2. Uniform 2-view EoT evaluation of the final population (48 genomes)
    final_pop: list[Genome] = ckpt.get("population", [])
    pop_ev2 = _uniform_clip_eot_eval(
        genomes=final_pop,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        jitter_views=1,
        max_shift_px=1.0,
        tau=20.0,
        gamma_amb=50.0,
    )
    pop_margins = np.asarray(pop_ev2["eot_margin"], dtype=np.float64)
    pop_uvars = np.asarray(pop_ev2["u_var"], dtype=np.float64)

    # 3. Kumar-exact LayerizedCPPN UFR audit on Top-3 diverse elites
    ufr_records: list[dict[str, Any]] = []
    for rank, item in enumerate(top3_items, start=1):
        genome = all_eval_genomes[item["idx"]]
        audit_genome = _canonicalize_for_renderer(genome)
        audit = audit_genome_kumar_ufr(
            genome=audit_genome,
            renderer=renderer,
            dinov2_encoder=encoder.dinov2,
            render_size=112,
            num_sweeps=ufr_sweeps,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            seed=seed * 10 + rank,
        )
        rec = audit.to_dict()
        rec["col_sweep_sym_preservation"] = float(audit.sweep_report.mean_sym_preservation)
        rec["col_sweep_sym_degradation"] = float(audit.sweep_report.mean_sym_degradation)
        rec["regime"] = regime.key
        rec["seed"] = int(seed)
        rec["rank"] = int(rank)
        rec["concept_label"] = item["uniform_concept_label"]
        rec["uniform_eot_margin"] = float(item["uniform_eot_margin"])
        rec["uniform_u_eot"] = float(item["uniform_u_eot"])
        rec["uniform_u_var"] = float(item["uniform_u_var"])
        rec["u_detail_eot"] = float(item["u_detail_eot"])
        rec["generation"] = int(item["generation"])
        ufr_records.append(rec)

    def _safe_mean(vals: Sequence[float]) -> float:
        return float(np.mean(vals)) if len(vals) > 0 else 0.0

    def _safe_max(vals: Sequence[float]) -> float:
        return float(np.max(vals)) if len(vals) > 0 else 0.0

    niche_top_margins_2v = [d["uniform_eot_margin"] for d in uniform_niches_2v.values()]
    niche_top_u_eots_2v = [d["uniform_u_eot"] for d in uniform_niches_2v.values()]
    niche_top_u_detail = [d["u_detail_eot"] for d in uniform_niches_2v.values()]
    niche_all_uvars_2v = [d["uniform_u_var"] for d in niche_items]
    niche_all_drops_2v = [d["margin_drop_2view"] for d in niche_items]
    niche_all_pos_2v = [1.0 if d["uniform_eot_margin"] > 0.0 else 0.0 for d in niche_items]
    niche_all_pos_5v = [1.0 if d["stress_5view_eot_margin"] > 0.0 else 0.0 for d in niche_items]
    niche_all_uvars_5v = [d["stress_5view_u_var"] for d in niche_items]
    niche_all_margins_5v = [d["stress_5view_eot_margin"] for d in niche_items]
    niche_all_drops_5v = [d["stress_5view_margin_drop"] for d in niche_items]
    niche_all_ms_pos = [1.0 if d["multiscale_min_margin"] > 0.0 else 0.0 for d in niche_items]
    niche_all_ms_drop_mean = [d["multiscale_drop_mean"] for d in niche_items]
    niche_all_ms_drop_worst = [d["multiscale_drop_worst"] for d in niche_items]
    niche_all_u_detail = [d["u_detail_eot"] for d in niche_items]

    ufr_mean: dict[str, float] = {}
    for k in (
        "layerize_max_abs_diff",
        "num_nodes",
        "num_hidden_nodes",
        "num_enabled_conns",
        "max_depth",
        "num_novel_maps",
        "novel_map_fraction",
        "raw_active_hidden_sym_energy",
        "pca_active_hidden_sym_energy",
        "output_sym_energy",
        "col_sweep_straightness",
        "col_sweep_active_straightness",
        "col_sweep_mid_jitter",
        "col_sweep_active_mid_jitter",
        "col_sweep_min_id_retention",
        "col_sweep_sym_energy",
        "col_sweep_sym_preservation",
    ):
        vals = [float(r[k]) for r in ufr_records]
        ufr_mean[k] = float(max(vals)) if k == "layerize_max_abs_diff" else _safe_mean(vals)

    arch_sum = summary["archive_summary"]
    div_sum = summary["diversity_stats"]
    comp_sum = summary["complexity_stats"]

    pos_2v_frac = _safe_mean(niche_all_pos_2v)
    heldout_metrics: dict[str, Any] = {}
    if ev_ho is not None:
        ho_pos = [1.0 if d["heldout_view_eot_margin"] > 0.0 else 0.0 for d in niche_items]
        ho_frac = _safe_mean(ho_pos)
        ho_niches = {d["heldout_view_concept_label"] for d in evaluated_items if d["heldout_view_eot_margin"] > 0.0}
        heldout_metrics = {
            "heldout_view_pos_elite_frac": ho_frac,
            "heldout_view_false_positive_rate": float(1.0 - ho_frac),
            "heldout_view_num_niches": int(len(ho_niches)),
            "heldout_view_mean_eot_margin": _safe_mean([d["heldout_view_eot_margin"] for d in niche_items]),
            "heldout_view_top8_mean_eot_margin": _safe_mean([d["heldout_view_eot_margin"] for d in top8_items]),
            "heldout_view_mean_u_var": _safe_mean([d["heldout_view_u_var"] for d in niche_items]),
        }
    result = {
        "schema_version": UNIFORM_EVAL_SCHEMA_VERSION,
        "regime": regime.key,
        "seed": int(seed),
        "run_dir": _to_repo_rel_posix(run_dir),
        "ckpt_name": ckpt_path.name,
        "ckpt_mtime_ns": int(ckpt_stat.st_mtime_ns),
        "ckpt_size": int(ckpt_stat.st_size),
        "ufr_sweeps": int(ufr_sweeps),
        "clip_model_name": resolved_clip_model,
        "heldout_view_offsets": heldout_key,
        "metric_scope_notes": METRIC_SCOPE_NOTES,
        "wall_time_s": float(summary["total_wall_time_s"]),
        "eval_time_s": float(time.perf_counter() - t0),
        "metrics": {
            # Archive niche discovery (raw & uniform EoT-verified)
            "raw_num_niches": int(arch_sum["num_niches"]),
            "raw_total_niche_elites": int(arch_sum["total_niche_elites"]),
            "total_branches": int(arch_sum["total_branches"]),
            "uniform_eot_num_niches": int(len(uniform_niches_2v)),
            "uniform_eot_positive_elite_frac": pos_2v_frac,
            "archive_2v_false_positive_rate": float(1.0 - pos_2v_frac),
            "insample_2v_survival_frac": pos_2v_frac,
            **heldout_metrics,
            "uniform_archive_max_eot_margin": _safe_max([d["uniform_eot_margin"] for d in evaluated_items]),
            "uniform_archive_mean_top_niche_eot_margin": _safe_mean(niche_top_margins_2v),
            "uniform_archive_top8_mean_eot_margin": _safe_mean([d["uniform_eot_margin"] for d in top8_items]),
            "uniform_archive_mean_u_eot": _safe_mean(niche_top_u_eots_2v),
            "uniform_archive_mean_u_var": _safe_mean(niche_all_uvars_2v),
            "uniform_archive_max_u_var": _safe_max(niche_all_uvars_2v),
            "uniform_archive_margin_drop_2view": _safe_mean(niche_all_drops_2v),
            "top8_margin_drop_2view": _safe_mean([d["margin_drop_2view"] for d in top8_items]),
            # 5-view EoT jitter stress test
            "stress_5view_num_niches": int(len(uniform_niches_5v)),
            "stress_5view_pos_elite_frac": _safe_mean(niche_all_pos_5v),
            "stress_5view_mean_eot_margin": _safe_mean(niche_all_margins_5v),
            "stress_5view_top8_mean_eot_margin": _safe_mean([d["stress_5view_eot_margin"] for d in top8_items]),
            "stress_5view_mean_u_var": _safe_mean(niche_all_uvars_5v),
            "stress_5view_margin_drop": _safe_mean(niche_all_drops_5v),
            "top8_margin_drop_5view": _safe_mean([d["stress_5view_margin_drop"] for d in top8_items]),
            # Multi-scale native resolution invariance audit (64, 112, 224)
            "multiscale_pos_elite_frac": _safe_mean(niche_all_ms_pos),
            "multiscale_margin_drop_mean": _safe_mean(niche_all_ms_drop_mean),
            "multiscale_margin_drop_worst": _safe_mean(niche_all_ms_drop_worst),
            "top8_multiscale_margin_drop_worst": _safe_mean([d["multiscale_drop_worst"] for d in top8_items]),
            "top8_multiscale_pos_frac": _safe_mean([1.0 if d["multiscale_min_margin"] > 0.0 else 0.0 for d in top8_items]),
            # Detail-aware anti-silhouette EoT critic (u_detail_eot) & raw Top-1 exploit ratios
            "top8_mean_u_detail_eot": _safe_mean([d["u_detail_eot"] for d in top8_items]),
            "top8_max_u_detail_eot": _safe_max([d["u_detail_eot"] for d in top8_items]),
            "top8_pos_u_detail_eot_frac": _safe_mean([1.0 if d["u_detail_eot"] > 0.0 else 0.0 for d in top8_items]),
            "top8_detail_exploit_frac": _safe_mean([1.0 if d["u_detail_eot"] <= 0.0 else 0.0 for d in top8_items]),
            "archive_top_niche_mean_u_detail_eot": _safe_mean(niche_top_u_detail),
            "archive_all_niche_mean_u_detail_eot": _safe_mean(niche_all_u_detail),
            "raw_top1_single_margin": raw_top1_single,
            "raw_top1_eot_margin_2v": raw_top1_eot2,
            "raw_top1_eot_margin_5v": raw_top1_eot5,
            "raw_top1_u_detail_eot": raw_top1_u_detail,
            "raw_top1_exploit_ratio_2v": raw_top1_exploit_ratio_2v,
            "raw_top1_exploit_ratio_5v": raw_top1_exploit_ratio_5v,
            "raw_top1_exploit_ratio_ms": raw_top1_exploit_ratio_ms,
            "raw_top1_detail_exploit_flag": raw_top1_detail_exploit_flag,
            # Top-8 visual clone collapse & diversity
            "top8_unique_visual_clusters": top8_unique_visual_clusters,
            "top8_visual_clone_count": top8_visual_clone_count,
            "top8_unique_dino_080": top8_unique_dino_080,
            "top8_unique_dino_085": top8_unique_dino_085,
            "top8_unique_clip_090": top8_unique_clip_090,
            "top8_mean_pairwise_dino_cos": top8_mean_pairwise_dino_cos,
            "top8_max_pairwise_dino_cos": top8_max_pairwise_dino_cos,
            "top8_mean_pairwise_clip_cos": top8_mean_pairwise_clip_cos,
            "top8_dino_erank": top8_dino_erank,
            "top8_clip_erank": top8_clip_erank,
            # Uniform final-population EoT quality
            "uniform_final_pop_eot_margin_mean": float(pop_margins.mean()) if pop_margins.size else 0.0,
            "uniform_final_pop_pos_frac": float((pop_margins > 0.0).mean()) if pop_margins.size else 0.0,
            "uniform_final_pop_u_var_mean": float(pop_uvars.mean()) if pop_uvars.size else 0.0,
            # Representation diversity & exploration (all uniform view-0 embeddings)
            "final_dino_erank": float(div_sum["final_dino_erank"]),
            "final_dino_koleo": float(div_sum["final_dino_koleo"]),
            "final_clip_erank": float(div_sum["final_clip_erank"]),
            "final_clip_koleo": float(div_sum["final_clip_koleo"]),
            "niche_elites_dino_erank": float(niche_elites_dino_erank),
            "niche_elites_clip_erank": float(niche_elites_clip_erank),
            "mean_late_revisit_rate": float(div_sum["mean_late_revisit_rate"]),
            # CPPN complexity
            "final_mean_nodes": float(comp_sum["final_mean_nodes"]),
            "final_max_nodes": int(comp_sum["final_max_nodes"]),
            "final_mean_conns": float(comp_sum["final_mean_conns"]),
            "final_max_conns": int(comp_sum["final_max_conns"]),
            "final_mean_depth": float(comp_sum["final_mean_depth"]),
            "final_active_species": int(comp_sum["final_active_species"]),
            # Per-run Top-3 Kumar UFR summary
            "ufr_max_abs_diff": float(ufr_mean["layerize_max_abs_diff"]),
            "ufr_num_nodes": float(ufr_mean["num_nodes"]),
            "ufr_num_hidden_nodes": float(ufr_mean["num_hidden_nodes"]),
            "ufr_num_enabled_conns": float(ufr_mean["num_enabled_conns"]),
            "ufr_max_depth": float(ufr_mean["max_depth"]),
            "ufr_novel_map_fraction": float(ufr_mean["novel_map_fraction"]),
            "ufr_num_novel_maps": float(ufr_mean["num_novel_maps"]),
            "ufr_raw_hidden_sym": float(ufr_mean["raw_active_hidden_sym_energy"]),
            "ufr_pca_hidden_sym": float(ufr_mean["pca_active_hidden_sym_energy"]),
            "ufr_output_sym": float(ufr_mean["output_sym_energy"]),
            "ufr_col_sweep_straightness": float(ufr_mean["col_sweep_straightness"]),
            "ufr_col_sweep_active_straightness": float(ufr_mean["col_sweep_active_straightness"]),
            "ufr_col_sweep_active_mid_jitter": float(ufr_mean["col_sweep_active_mid_jitter"]),
            "ufr_col_sweep_min_id_retention": float(ufr_mean["col_sweep_min_id_retention"]),
            "ufr_col_sweep_sym_energy": float(ufr_mean["col_sweep_sym_energy"]),
            "ufr_col_sweep_sym_preservation": float(ufr_mean["col_sweep_sym_preservation"]),
        },
        "uniform_discovered_concepts": sorted(uniform_niches_2v.keys()),
        "top8_diverse_elites": top8_items,
        "top3_ufr_audits": ufr_records,
    }

    eval_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"  [uniform eval done in {result['eval_time_s']:.1f}s] {regime.key} seed={seed}: "
        f"niches={result['metrics']['uniform_eot_num_niches']} (raw={result['metrics']['raw_num_niches']}), "
        f"2vSurv(in-sample)={result['metrics']['uniform_eot_positive_elite_frac']*100:.1f}%, "
        + (
            f"heldoutSurv={result['metrics']['heldout_view_pos_elite_frac']*100:.1f}%, "
            if "heldout_view_pos_elite_frac" in result["metrics"]
            else ""
        )
        +
        f"top8_EoT={result['metrics']['uniform_archive_top8_mean_eot_margin']:+.4f}, "
        f"top8_uDet={result['metrics']['top8_mean_u_detail_eot']:+.4f}, "
        f"top8_clust={result['metrics']['top8_unique_visual_clusters']}/8, "
        f"DINO_eRank={result['metrics']['final_dino_erank']:.1f}, "
        f"CLIP_eRank={result['metrics']['final_clip_erank']:.1f}, "
        f"rev={result['metrics']['mean_late_revisit_rate']:.4f}, "
        f"UFR_nov={result['metrics']['ufr_novel_map_fraction']*100:.1f}%, "
        f"UFR_str={result['metrics']['ufr_col_sweep_active_straightness']:.3f}, "
        f"UFR_symP={result['metrics']['ufr_col_sweep_sym_preservation']:.3f}",
        flush=True,
    )
    return result


# Higher-is-better directionality for paired win counts (True = higher better, False = lower better)
METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "raw_num_niches": True,
    "uniform_eot_num_niches": True,
    "uniform_eot_positive_elite_frac": True,
    "archive_2v_false_positive_rate": False,
    "insample_2v_survival_frac": True,
    "heldout_view_pos_elite_frac": True,
    "heldout_view_false_positive_rate": False,
    "heldout_view_num_niches": True,
    "heldout_view_mean_eot_margin": True,
    "heldout_view_top8_mean_eot_margin": True,
    "heldout_view_mean_u_var": False,
    "uniform_archive_max_eot_margin": True,
    "uniform_archive_mean_top_niche_eot_margin": True,
    "uniform_archive_top8_mean_eot_margin": True,
    "uniform_archive_mean_u_eot": True,
    "uniform_archive_mean_u_var": False,
    "uniform_archive_max_u_var": False,
    "uniform_archive_margin_drop_2view": False,
    "top8_margin_drop_2view": False,
    "stress_5view_num_niches": True,
    "stress_5view_pos_elite_frac": True,
    "stress_5view_mean_eot_margin": True,
    "stress_5view_top8_mean_eot_margin": True,
    "stress_5view_mean_u_var": False,
    "stress_5view_margin_drop": False,
    "top8_margin_drop_5view": False,
    "multiscale_pos_elite_frac": True,
    "multiscale_margin_drop_mean": False,
    "multiscale_margin_drop_worst": False,
    "top8_multiscale_margin_drop_worst": False,
    "top8_multiscale_pos_frac": True,
    "top8_mean_u_detail_eot": True,
    "top8_max_u_detail_eot": True,
    "top8_pos_u_detail_eot_frac": True,
    "top8_detail_exploit_frac": False,
    "archive_top_niche_mean_u_detail_eot": True,
    "archive_all_niche_mean_u_detail_eot": True,
    "raw_top1_exploit_ratio_2v": False,
    "raw_top1_exploit_ratio_5v": False,
    "raw_top1_exploit_ratio_ms": False,
    "raw_top1_detail_exploit_flag": False,
    "top8_unique_visual_clusters": True,
    "top8_visual_clone_count": False,
    "top8_unique_dino_080": True,
    "top8_unique_dino_085": True,
    "top8_unique_clip_090": True,
    "top8_mean_pairwise_dino_cos": False,
    "top8_max_pairwise_dino_cos": False,
    "top8_mean_pairwise_clip_cos": False,
    "top8_dino_erank": True,
    "top8_clip_erank": True,
    "uniform_final_pop_eot_margin_mean": True,
    "uniform_final_pop_pos_frac": True,
    "uniform_final_pop_u_var_mean": False,
    "final_dino_erank": True,
    "final_dino_koleo": True,
    "final_clip_erank": True,
    "final_clip_koleo": True,
    "niche_elites_dino_erank": True,
    "niche_elites_clip_erank": True,
    "mean_late_revisit_rate": False,
    "final_mean_nodes": True,
    "final_mean_conns": True,
    "final_mean_depth": True,
    "ufr_num_nodes": False,
    "ufr_num_enabled_conns": False,
    "ufr_max_depth": False,
    "ufr_novel_map_fraction": True,
    "ufr_num_novel_maps": True,
    "ufr_raw_hidden_sym": False,
    "ufr_pca_hidden_sym": False,
    "ufr_output_sym": False,
    "ufr_col_sweep_straightness": True,
    "ufr_col_sweep_active_straightness": True,
    "ufr_col_sweep_active_mid_jitter": False,
    "ufr_col_sweep_min_id_retention": True,
    "ufr_col_sweep_sym_energy": False,
    "ufr_col_sweep_sym_preservation": True,
}


def _exact_paired_sign_flip_pvalue(deltas: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n sign flips.

    C5: Returns ``float('nan')`` if any input is non-finite (never silently p=0.0).
    """
    d = np.asarray(deltas, dtype=np.float64).reshape(-1)
    n = int(d.size)
    if n == 0:
        return 1.0
    if not np.all(np.isfinite(d)):
        return float("nan")
    obs = abs(float(d.sum()))
    tol = 1e-12 * max(1.0, obs)
    if n <= 20:
        return sign_flip_pvalues(d)[0]
    rng = np.random.default_rng(202605)
    signs = rng.choice([-1.0, 1.0], size=(100_000, n))
    sums = np.abs((signs * d[None, :]).sum(axis=1))
    return float((sums >= obs - tol).mean())


def _paired_t_ci95(deltas: np.ndarray) -> list[float]:
    """Paired Student-t 95% interval on the mean difference; ``[nan, nan]`` if any delta is non-finite."""
    d = np.asarray(deltas, dtype=np.float64).reshape(-1)
    if d.size == 0 or not np.all(np.isfinite(d)):
        return [float("nan"), float("nan")]
    lo, hi = paired_t_interval(d, confidence=0.95)
    return [float(lo), float(hi)]


def aggregate_results(
    eval_results: dict[tuple[str, int], dict[str, Any]],
    trajectories: dict[tuple[str, int], list[dict[str, Any]]],
    seeds: Sequence[int],
    generations: int,
    output_dir: Path,
    curves_path: Path,
    showcase_path: Path,
    base_cfg: ExperimentConfig | None = None,
    heldout_offsets: Sequence[tuple[float, float]] | None = None,
    bar_elite_copies: bool = False,
) -> dict[str, Any]:
    """Aggregate per-run metrics into N-seed stats, paired tests, JSON & CSV (repo-relative paths)."""
    sample_metrics = next(iter(eval_results.values()))["metrics"]
    metric_keys = list(sample_metrics.keys())
    n_seeds = len(seeds)

    def _finite_arr(values: Sequence[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        return arr[np.isfinite(arr)]

    regime_agg: dict[str, dict[str, Any]] = {}
    for regime in REGIMES:
        per_metric: dict[str, dict[str, Any]] = {}
        for k in metric_keys:
            vals = [float(eval_results[(regime.key, s)]["metrics"][k]) for s in seeds]
            arr = _finite_arr(vals)
            sample_sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            per_metric[k] = {
                "mean": float(arr.mean()) if arr.size else float("nan"),
                "std": sample_sd,
                "std_sample": sample_sd,
                "std_ddof0": float(arr.std(ddof=0)) if arr.size else 0.0,
                "min": float(arr.min()) if arr.size else float("nan"),
                "max": float(arr.max()) if arr.size else float("nan"),
                "n_valid": int(arr.size),
                "n_total": int(len(vals)),
                "values": [float(v) for v in vals],
                "per_seed": {str(s): float(v) for s, v in zip(seeds, vals)},
            }

        wall_vals = np.asarray(
            [float(eval_results[(regime.key, s)]["wall_time_s"]) for s in seeds],
            dtype=np.float64,
        )
        wall_sd = float(wall_vals.std(ddof=1)) if wall_vals.size > 1 else 0.0
        per_metric["wall_time_s"] = {
            "mean": float(wall_vals.mean()),
            "std": wall_sd,
            "std_sample": wall_sd,
            "std_ddof0": float(wall_vals.std(ddof=0)),
            "min": float(wall_vals.min()),
            "max": float(wall_vals.max()),
            "values": [float(v) for v in wall_vals.tolist()],
            "per_seed": {str(s): float(v) for s, v in zip(seeds, wall_vals.tolist())},
        }

        # Aggregate all 3*N UFR elites directly across all seeds (15 elites/regime for 5 seeds)
        all_ufr_elites: list[dict[str, Any]] = []
        for s in seeds:
            all_ufr_elites.extend(eval_results[(regime.key, s)]["top3_ufr_audits"])
        ufr_pooled_agg: dict[str, dict[str, float]] = {}
        ufr_keys = (
            "layerize_max_abs_diff",
            "num_nodes",
            "num_hidden_nodes",
            "num_enabled_conns",
            "max_depth",
            "num_novel_maps",
            "novel_map_fraction",
            "raw_active_hidden_sym_energy",
            "pca_active_hidden_sym_energy",
            "output_sym_energy",
            "col_sweep_straightness",
            "col_sweep_active_straightness",
            "col_sweep_mid_jitter",
            "col_sweep_active_mid_jitter",
            "col_sweep_min_id_retention",
            "col_sweep_sym_energy",
            "col_sweep_sym_preservation",
        )
        for uk in ufr_keys:
            uvals = _finite_arr([float(e[uk]) for e in all_ufr_elites])
            u_sd = float(uvals.std(ddof=1)) if uvals.size > 1 else 0.0
            ufr_pooled_agg[uk] = {
                "mean": float(uvals.mean()) if uvals.size else float("nan"),
                "std": u_sd,
                "std_sample": u_sd,
                "std_ddof0": float(uvals.std(ddof=0)) if uvals.size else 0.0,
                "max": float(uvals.max()) if uvals.size else float("nan"),
                "min": float(uvals.min()) if uvals.size else float("nan"),
            }

        ufr_count_key = f"ufr_{len(all_ufr_elites)}elite_summary"
        regime_agg[regime.key] = {
            "short_label": regime.short_label,
            "display_label": regime.display_label,
            "config": {
                "lambda_epi": regime.lambda_epi,
                "lambda_prag": regime.lambda_prag,
                "use_eot": regime.use_eot,
                "gamma_amb": regime.gamma_amb,
            },
            "metrics": per_metric,
            "ufr_elites_count": len(all_ufr_elites),
            "ufr_pooled_summary": ufr_pooled_agg,
            ufr_count_key: ufr_pooled_agg,
            "ufr_elites": all_ufr_elites,
        }

    # Paired seed comparisons: win counts, exact 2^n sign-flip permutation p, paired-t 95% interval
    paired: dict[str, dict[str, Any]] = {}
    comparisons = (
        ("full_vs_control_a", "full_eot_efe", "control_a_no_bald"),
        ("full_vs_control_b", "full_eot_efe", "control_b_no_eot"),
        ("control_b_vs_control_a", "control_b_no_eot", "control_a_no_bald"),
    )
    for comp_name, lhs_key, rhs_key in comparisons:
        comp_dict: dict[str, Any] = {}
        for k, higher_better in METRIC_HIGHER_IS_BETTER.items():
            if k not in sample_metrics:
                continue
            wins = 0
            losses = 0
            ties = 0
            lhs_vals: list[float] = []
            rhs_vals: list[float] = []
            deltas: list[float] = []
            for s in seeds:
                lv = float(eval_results[(lhs_key, s)]["metrics"][k])
                rv = float(eval_results[(rhs_key, s)]["metrics"][k])
                lhs_vals.append(lv)
                rhs_vals.append(rv)
                deltas.append(lv - rv)
                if abs(lv - rv) <= 1e-12:
                    ties += 1
                elif (lv > rv) if higher_better else (lv < rv):
                    wins += 1
                else:
                    losses += 1
            l_arr = np.asarray(lhs_vals, dtype=np.float64)
            r_arr = np.asarray(rhs_vals, dtype=np.float64)
            d_arr = np.asarray(deltas, dtype=np.float64)
            lhs_mean = float(l_arr.mean())
            rhs_mean = float(r_arr.mean())
            raw_ratio = float(lhs_mean / rhs_mean) if abs(rhs_mean) > 1e-12 else None
            inv_ratio = float(rhs_mean / lhs_mean) if abs(lhs_mean) > 1e-12 else None
            pct_delta = (
                float(100.0 * (lhs_mean - rhs_mean) / abs(rhs_mean))
                if abs(rhs_mean) > 1e-12
                else None
            )
            perm_p = _exact_paired_sign_flip_pvalue(d_arr)
            ci95 = _paired_t_ci95(d_arr)
            comp_dict[k] = {
                "wins": int(wins),
                "losses": int(losses),
                "ties": int(ties),
                "total_seeds": n_seeds,
                "higher_is_better": higher_better,
                "lhs_mean": lhs_mean,
                "rhs_mean": rhs_mean,
                "mean_delta": float(d_arr.mean()),
                "std_delta": float(d_arr.std(ddof=1)) if d_arr.size > 1 else 0.0,
                "std_delta_sample": float(d_arr.std(ddof=1)) if d_arr.size > 1 else 0.0,
                "std_delta_ddof0": float(d_arr.std(ddof=0)),
                "raw_ratio": raw_ratio,
                "inverse_ratio": inv_ratio,
                "pct_delta": pct_delta,
                "perm_p_two_sided": perm_p,
                "perm_num_flips": (1 << n_seeds) if n_seeds <= 20 else 100_000,
                "ci95_diff": ci95,
                "ci_method": "paired_t",
                "per_seed_delta": {str(s): float(d) for s, d in zip(seeds, deltas)},
                "deltas": [float(d) for d in deltas],
            }
        paired[comp_name] = comp_dict

    # Trajectory mean +/- std arrays per regime
    traj_agg: dict[str, dict[str, Any]] = {}
    traj_fields = (
        "num_niches",
        "effective_rank",
        "clip_effective_rank",
        "revisit_rate",
        "mean_nodes",
        "mean_conns",
        "mean_depth",
    )
    for regime in REGIMES:
        traj_agg[regime.key] = {}
        for field in traj_fields:
            mat = np.zeros((n_seeds, generations), dtype=np.float64)
            for s_idx, s in enumerate(seeds):
                recs = trajectories[(regime.key, s)]
                by_gen = {int(r["gen"]): float(r.get(field, 0.0)) for r in recs}
                last_v = 0.0
                for g in range(generations):
                    if g in by_gen:
                        last_v = by_gen[g]
                    mat[s_idx, g] = last_v
            traj_sd = mat.std(axis=0, ddof=1).tolist() if n_seeds > 1 else [0.0] * generations
            traj_agg[regime.key][field] = {
                "mean": mat.mean(axis=0).tolist(),
                "std": traj_sd,
                "std_sample": traj_sd,
                "std_ddof0": mat.std(axis=0, ddof=0).tolist(),
            }

    summary_json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"

    proto_dino, proto_clip = (
        _parse_dual_backbone_models(base_cfg.encoder.model_name)
        if base_cfg is not None
        else ("facebook/dinov2-small", "openai/clip-vit-base-patch32")
    )
    full_summary = {
        "experiment": "phase10e_controlled_ablation",
        "schema_version": UNIFORM_EVAL_SCHEMA_VERSION,
        "generations": int(generations),
        "num_seeds": n_seeds,
        "seeds": list(seeds),
        "protocol": {
            "clip_model": proto_clip,
            "dinov2_model": proto_dino,
            "render_size": int(base_cfg.cppn.render_size) if base_cfg is not None else 112,
            "pop_size": int(base_cfg.evolution.pop_size) if base_cfg is not None else 48,
            "num_parents": int(base_cfg.selection.num_parents) if base_cfg is not None else 12,
            "color_mode": str(base_cfg.cppn.color_mode) if base_cfg is not None else "hsv",
            "cpu_bf16": bool(base_cfg.encoder.cpu_bf16) if base_cfg is not None else True,
            "jitter_views": int(base_cfg.encoder.jitter_views) if base_cfg is not None else 1,
            "jitter_max_shift_px": float(base_cfg.encoder.jitter_max_shift_px) if base_cfg is not None else 1.0,
            "std_ddof_primary": 1,
            "ci_method": "paired_t",
            "perm_test": f"exact_two_sided_sign_flip_2^{n_seeds}",
            "heldout_view_offsets": (
                [[float(dx), float(dy)] for dx, dy in heldout_offsets] if heldout_offsets else None
            ),
            "metric_scope_notes": METRIC_SCOPE_NOTES,
            "bar_elite_copies": bool(bar_elite_copies),
        },
        "artifacts": {
            "output_dir": _to_repo_rel_posix(output_dir),
            "summary_json": _to_repo_rel_posix(summary_json_path),
            "summary_csv": _to_repo_rel_posix(csv_path),
            "curves_png": _to_repo_rel_posix(curves_path),
            "showcase_png": _to_repo_rel_posix(showcase_path),
        },
        "regimes": regime_agg,
        "paired_comparisons": paired,
        "per_run": {
            f"{r.key}_seed{s}": eval_results[(r.key, s)]
            for r in REGIMES
            for s in seeds
        },
        "trajectories": traj_agg,
    }

    summary_json_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    write_provenance(
        summary_json_path,
        build_provenance(
            {
                "script": "run_phase10_ablation",
                "seeds": list(seeds),
                "generations": int(generations),
                "base_cfg": base_cfg.to_dict() if base_cfg is not None else None,
                "protocol": full_summary["protocol"],
            },
            repo_root=REPO_ROOT,
        ),
    )

    # Write flat summary.csv (per-run rows + mean/std/std_sample/min/max aggregate rows)
    fieldnames = ["row_type", "regime", "seed", "wall_time_s"] + metric_keys
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for regime in REGIMES:
            for s in seeds:
                ev = eval_results[(regime.key, s)]
                row: dict[str, Any] = {
                    "row_type": "run",
                    "regime": regime.key,
                    "seed": s,
                    "wall_time_s": round(float(ev["wall_time_s"]), 2),
                }
                for k in metric_keys:
                    row[k] = ev["metrics"][k]
                writer.writerow(row)
        for regime in REGIMES:
            for stat_name in ("mean", "std", "std_sample", "min", "max"):
                agg_row: dict[str, Any] = {
                    "row_type": stat_name,
                    "regime": regime.key,
                    "seed": "all",
                    "wall_time_s": round(
                        float(regime_agg[regime.key]["metrics"]["wall_time_s"][stat_name]), 2
                    ),
                }
                for k in metric_keys:
                    agg_row[k] = regime_agg[regime.key]["metrics"][k][stat_name]
                writer.writerow(agg_row)

    return full_summary


def generate_ablation_curves_figure(
    summary: dict[str, Any],
    save_path: Path,
) -> Path:
    """Generate publication-grade 4-panel Phase 10E ablation figure with N-seed mean +/- 1 SD."""
    gens = np.arange(int(summary["generations"]))
    n_seeds = len(summary["seeds"])
    trajs = summary["trajectories"]
    regimes_data = summary["regimes"]
    n_ufr_elites = int(next(iter(regimes_data.values())).get("ufr_elites_count", 3 * n_seeds))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4), dpi=180, facecolor="white")
    ax_niche, ax_erank, ax_rev, ax_ufr = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Positive Niches Discovered over Generations ---
    for r in REGIMES:
        m = np.asarray(trajs[r.key]["num_niches"]["mean"])
        s = np.asarray(trajs[r.key]["num_niches"]["std"])
        u_final = regimes_data[r.key]["metrics"]["uniform_eot_num_niches"]["mean"]
        u_std = regimes_data[r.key]["metrics"]["uniform_eot_num_niches"]["std"]
        label = f"{r.short_label} (EoT-verified: {u_final:.1f}±{u_std:.1f})"
        ax_niche.plot(gens, m, color=r.color, lw=2.3, label=label)
        ax_niche.fill_between(gens, np.maximum(0.0, m - s), m + s, color=r.color, alpha=0.16)
        ax_niche.scatter(
            [gens[-1]],
            [u_final],
            color=r.color,
            marker=r.marker,
            s=62,
            edgecolor="black",
            linewidth=0.9,
            zorder=5,
        )
    ax_niche.set_title("A. Positive Concept Niches Discovered (of 64)")
    ax_niche.set_xlabel("Generation")
    ax_niche.set_ylabel("Distinct Positive Niches")
    ax_niche.set_xlim(0, gens[-1] + 6)
    ax_niche.set_ylim(0.0, max(50.0, ax_niche.get_ylim()[1] * 1.12))
    ax_niche.grid(True, alpha=0.28, linestyle="--")
    ax_niche.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)
    ax_niche.text(
        0.98,
        0.04,
        f"Markers at gen {gens[-1]} = uniform 2-view EoT-verified niches ({n_seeds}-seed mean ± 1 SD)",
        transform=ax_niche.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color="#475569",
    )

    # --- Panel B: Archive DINOv2 & CLIP Effective Rank ---
    for r in REGIMES:
        dm = np.asarray(trajs[r.key]["effective_rank"]["mean"])
        ds = np.asarray(trajs[r.key]["effective_rank"]["std"])
        cm = np.asarray(trajs[r.key]["clip_effective_rank"]["mean"])
        cs = np.asarray(trajs[r.key]["clip_effective_rank"]["std"])
        ax_erank.plot(gens, dm, color=r.color, lw=2.3, linestyle="-", label=f"{r.short_label} — DINOv2 ({dm[-1]:.1f}±{ds[-1]:.1f})")
        ax_erank.fill_between(gens, dm - ds, dm + ds, color=r.color, alpha=0.15)
        ax_erank.plot(gens, cm, color=r.color, lw=1.8, linestyle="--", label=f"{r.short_label} — CLIP ({cm[-1]:.1f}±{cs[-1]:.1f})")
        ax_erank.fill_between(gens, cm - cs, cm + cs, color=r.color, alpha=0.08)
    ax_erank.set_title("B. Archive Representation Diversity (DINOv2 & CLIP eRank)")
    ax_erank.set_xlabel("Generation")
    ax_erank.set_ylabel("Effective Rank (higher = broader exploration)")
    ax_erank.set_xlim(0, gens[-1])
    ax_erank.grid(True, alpha=0.28, linestyle="--")
    ax_erank.legend(loc="lower right", ncol=1, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel C: Late Revisit Rate & CPPN Complexity (Mean Nodes) ---
    ax_rev_r = ax_rev.twinx()
    max_nodes_val = 14.0
    for r in REGIMES:
        rm = np.asarray(trajs[r.key]["revisit_rate"]["mean"])
        rs = np.asarray(trajs[r.key]["revisit_rate"]["std"])
        late_mean = regimes_data[r.key]["metrics"]["mean_late_revisit_rate"]["mean"]
        late_std = regimes_data[r.key]["metrics"]["mean_late_revisit_rate"]["std"]
        kernel = np.ones(9) / 9.0
        rm_smooth = np.convolve(rm, kernel, mode="same")
        rs_smooth = np.convolve(rs, kernel, mode="same")
        ax_rev.plot(
            gens[10:],
            rm_smooth[10:],
            color=r.color,
            lw=2.3,
            linestyle="-",
            label=f"{r.short_label} Revisit ({late_mean:.3f}±{late_std:.3f})",
        )
        ax_rev.fill_between(
            gens[10:],
            np.maximum(0.0, rm_smooth[10:] - rs_smooth[10:]),
            rm_smooth[10:] + rs_smooth[10:],
            color=r.color,
            alpha=0.14,
        )

        nm = np.asarray(trajs[r.key]["mean_nodes"]["mean"])
        ns = np.asarray(trajs[r.key]["mean_nodes"]["std"])
        max_nodes_val = max(max_nodes_val, float(np.max(nm + ns)))
        ax_rev_r.plot(
            gens,
            nm,
            color=r.color,
            lw=1.7,
            linestyle=":",
            label=f"{r.short_label} Nodes ({nm[-1]:.1f}±{ns[-1]:.1f})",
        )
        ax_rev_r.fill_between(gens, nm - ns, nm + ns, color=r.color, alpha=0.05)

    ax_rev.set_title("C. Late Revisit Rate (solid) & CPPN Nodes (dotted)")
    ax_rev.set_xlabel("Generation")
    ax_rev.set_ylabel("DINOv2 Revisit Rate (lower = less collapse)")
    ax_rev_r.set_ylabel("Mean CPPN Nodes (dotted)")
    ax_rev.set_xlim(0, gens[-1])
    max_rev_y = max(
        0.22,
        max(float(np.max(trajs[r.key]["revisit_rate"]["mean"][10:])) * 1.55 for r in REGIMES),
    )
    ax_rev.set_ylim(0.0, min(1.05, max_rev_y))
    ax_rev_r.set_ylim(8.0, max(22.0, max_nodes_val * 1.25))
    ax_rev.grid(True, alpha=0.28, linestyle="--")

    h1, l1 = ax_rev.get_legend_handles_labels()
    h2, l2 = ax_rev_r.get_legend_handles_labels()
    ax_rev.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        ncol=1,
    )

    # --- Panel D: LayerizedCPPN Kumar-Exact UFR Bar Comparison (3*N elites/regime) ---
    ufr_specs = [
        ("novel_map_fraction", "Novel Maps\n(frac)", 1.0),
        ("col_sweep_active_straightness", "Col-Sweep\nStraightness", 1.0),
        ("col_sweep_sym_preservation", "Symmetry\nPreserv.", 1.0),
        ("col_sweep_active_mid_jitter", "Mid-Sweep\nJitter (×100)", 100.0),
    ]
    x = np.arange(len(ufr_specs))
    width = 0.25
    top_y = 1.0
    for idx, r in enumerate(REGIMES):
        up = regimes_data[r.key]["ufr_pooled_summary"]
        means = [up[k]["mean"] * scale for k, _, scale in ufr_specs]
        stds = [up[k]["std"] * scale for k, _, scale in ufr_specs]
        offset = (idx - 1) * width
        bars = ax_ufr.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=3.5,
            color=r.color,
            alpha=0.88,
            edgecolor="#1e293b",
            linewidth=0.7,
            label=r.short_label,
        )
        for bar, val, err in zip(bars, means, stds):
            y_pos = bar.get_height() + err + 0.03
            top_y = max(top_y, y_pos + 0.14)
            ax_ufr.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#0f172a",
                fontweight="bold",
            )

    ax_ufr.set_title(f"D. LayerizedCPPN UFR Audit (Top-3 × {n_seeds} Seeds = {n_ufr_elites} Elites)")
    ax_ufr.set_xticks(x)
    ax_ufr.set_xticklabels([lbl for _, lbl, _ in ufr_specs])
    ax_ufr.set_ylabel(f"Metric Value (mean ± 1 SD across {n_ufr_elites} elites)")
    ax_ufr.set_ylim(0.0, max(1.30, top_y * 1.15))
    ax_ufr.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax_ufr.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle(
        f"Phase 10E Controlled {n_seeds}-Seed Ablation ({summary['generations']} Gens, ViT-B/32, 64-Concept Multi-Niche Archive)\n"
        "Isolating BALD Epistemic Value (Control A) and EoT Pragmatic Hardening (Control B)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, facecolor="white")
    plt.close(fig)
    return save_path


@torch.no_grad()
def generate_seed42_showcase_figure(
    output_dir: Path,
    eval_results: dict[tuple[str, int], dict[str, Any]],
    save_path: Path,
    seed: int = 42,
    tile_size: int = 256,
    top_k: int = 8,
    device: torch.device | str = "cpu",
) -> Path:
    """Render 3-row x 8-col 256x256 side-by-side comparison of Seed 42 Top-8 elites."""
    fig, axes = plt.subplots(
        len(REGIMES),
        top_k,
        figsize=(top_k * 2.60 + 1.1, len(REGIMES) * 3.30 + 1.05),
        dpi=150,
        facecolor="#0f1117",
        squeeze=False,
    )

    for row_idx, r in enumerate(REGIMES):
        run_dir = output_dir / r.key / f"seed_{seed}"
        ckpt = safe_load_checkpoint(_find_latest_checkpoint(run_dir), map_location="cpu")
        cppn_cfg = _cppn_cfg_from_ckpt(ckpt)
        renderer = CPPNRenderer(cppn_cfg, device=device)
        archive = MultiNicheBranchingArchive()
        archive.load_state_dict(ckpt["archive"])

        genome_map: dict[int, Genome] = {}
        for bucket in archive.niches.values():
            for e in bucket:
                genome_map[int(e.genome.genome_id)] = e.genome
        for e in archive.frontier_pool:
            genome_map.setdefault(int(e.genome.genome_id), e.genome)

        ev = eval_results[(r.key, seed)]
        top_items = ev["top8_diverse_elites"][:top_k]
        m = ev["metrics"]

        for col_idx in range(top_k):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#0f1117")
            if col_idx < len(top_items):
                item = top_items[col_idx]
                gid = int(item["genome_id"])
                genome = genome_map.get(gid)
                if genome is None:
                    ax.text(
                        0.5,
                        0.5,
                        f"Missing genome\n(id={gid})",
                        ha="center",
                        va="center",
                        color="#94a3b8",
                        fontsize=8.5,
                        transform=ax.transAxes,
                    )
                    ax.set_title(
                        f"#{col_idx + 1} {item.get('uniform_concept_label', '?')}\n(stale cache ID)",
                        fontsize=7.9,
                        color="#94a3b8",
                        pad=4,
                    )
                else:
                    img = renderer.render_batch([genome], render_size=tile_size)[0]
                    img_np = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                    ax.imshow(img_np, interpolation="bilinear")
                    margin = float(item["uniform_eot_margin"])
                    u_det = float(item.get("u_detail_eot", 0.0))
                    sign = "+" if margin >= 0 else ""
                    dsign = "+" if u_det >= 0 else ""
                    ax.set_title(
                        f"#{col_idx + 1} {item['uniform_concept_label']}\n"
                        f"EoT {sign}{margin:.3f} | uDet {dsign}{u_det:.3f}\n"
                        f"g{item['generation']} | {item['num_nodes']}N/{item['num_conns']}E",
                        fontsize=7.9,
                        color="#f1f5f9",
                        fontweight="bold" if margin > 0 else "normal",
                        pad=4,
                    )
                    edge_col = "#22c55e" if margin > 0 else "#64748b"
                    for spine in ax.spines.values():
                        spine.set_edgecolor(edge_col)
                        spine.set_linewidth(1.5 if margin > 0 else 0.9)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])

            if col_idx == 0:
                ax.set_ylabel(
                    f"{r.short_label}\n"
                    f"EoT niches: {m['uniform_eot_num_niches']}\n"
                    f"DINO eRank: {m['final_dino_erank']:.1f}\n"
                    f"Rev: {m['mean_late_revisit_rate']:.3f}\n"
                    f"Top-8 Clust: {m['top8_unique_visual_clusters']}/8",
                    color="#f8fafc",
                    fontsize=8.8,
                    fontweight="bold",
                    labelpad=8,
                )

    fig.suptitle(
        f"Phase 10E Controlled Ablation — Seed {seed} Top-{top_k} Diverse Elites ({tile_size}×{tile_size}, Uniform 2-View EoT Margin)",
        fontsize=13.5,
        color="#f8fafc",
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.955))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


def _parse_seeds_list(raw_seeds: Sequence[str]) -> list[int]:
    """Accept both space-separated (`--seeds 42 137 256`) and comma-separated (`--seeds 42,137`)."""
    out: list[int] = []
    for item in raw_seeds:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 10E controlled multi-seed x 3-regime 200-gen ablation."
    )
    parser.add_argument("--config", type=str, default="configs/semantic_branching_efe.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/phase10_ablation_5seed")
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Override evolution.generations from --config (defaults to config value).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=[str(s) for s in DEFAULT_SEEDS],
        help="Seeds (space-separated or comma-separated, e.g. --seeds 42 137 256 512 1024).",
    )
    add_seed_preset_argument(parser)
    parser.add_argument(
        "--heldout-views",
        type=int,
        default=4,
        help="Number of held-out EoT evaluation views (0 disables the held-out survival metrics).",
    )
    parser.add_argument(
        "--heldout-view-seed",
        type=int,
        default=7771,
        help="Seed of the deterministic held-out view offsets (disjoint from admission offsets).",
    )
    parser.add_argument("--heldout-max-shift-px", type=float, default=1.0)
    parser.add_argument(
        "--bar-elite-copies",
        action="store_true",
        help="Bar NEAT's unmutated elite copies from selection in every arm. Needs an --output-dir of its own.",
    )
    parser.add_argument(
        "--num-threads",
        "--threads",
        dest="num_threads",
        type=int,
        default=3,
        help="CPU intra-op thread count (interop pinned to 1).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--ufr-sweeps", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume completed/partial runs.")
    parser.add_argument("--eval-only", action="store_true", help="Skip evolution; re-run evaluation & plots.")
    parser.add_argument("--force-reval", action="store_true", help="Recompute cached uniform_eval.json files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if device.type == "cpu" and args.num_threads and args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = REPO_ROOT / cfg_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    check_output_dir(output_dir, args.bar_elite_copies)
    from efe_picbreeder.seeds import resolve_seeds

    seeds = resolve_seeds(_parse_seeds_list(args.seeds), args.seed_preset, DEFAULT_SEEDS)
    heldout_offsets = (
        heldout_jitter_offsets(int(args.heldout_views), float(args.heldout_max_shift_px), int(args.heldout_view_seed))
        if int(args.heldout_views) > 0
        else None
    )
    base_cfg = load_config(cfg_path)
    effective_generations = (
        int(args.generations)
        if args.generations is not None
        else int(base_cfg.evolution.generations)
    )
    dino_model_name, clip_model_name = _parse_dual_backbone_models(base_cfg.encoder.model_name)

    t_all = time.perf_counter()
    print(
        f"=== Phase 10E Controlled {len(seeds)}-Seed Ablation ===\n"
        f"Config      : {_to_repo_rel_posix(cfg_path)}\n"
        f"Output dir  : {_to_repo_rel_posix(output_dir)}\n"
        f"Device      : {device}\n"
        f"Backbones   : {dino_model_name} + {clip_model_name}\n"
        f"Generations : {effective_generations}\n"
        f"Seeds       : {seeds}\n"
        f"Threads     : intra={torch.get_num_threads()} interop={torch.get_num_interop_threads()}\n"
        f"Regimes     : {[r.key for r in REGIMES]}",
        flush=True,
    )

    # Load shared frozen MultiBackboneEncoder + CLIP text prototypes ONCE
    print(f"Loading shared MultiBackboneEncoder on {device} ({dino_model_name} + {clip_model_name})...", flush=True)
    shared_encoder = MultiBackboneEncoder(
        dinov2_model_name=dino_model_name,
        clip_model_name=clip_model_name,
        device=device,
        dinov2_pooling=base_cfg.encoder.dinov2_pool,
        use_amp_bf16=base_cfg.encoder.use_amp_bf16,
        cpu_bf16=base_cfg.encoder.cpu_bf16,
    )
    print("Encoding shared 64 concrete & 10 abstract CLIP text prototypes...", flush=True)
    obj_embeds = encode_clip_text_prototypes(
        CONCRETE_CONCEPT_PROMPTS_64,
        model_name=clip_model_name,
        device=device,
    )
    abs_embeds = encode_clip_text_prototypes(
        ABSTRACT_CONTROL_PROMPTS_10,
        model_name=clip_model_name,
        device=device,
    )
    text_cache = get_clip_text_encoder_cache(
        model_name=clip_model_name,
        device=device,
    )
    critic_cache: dict[str, DetailAwareEoTCritic] = {}

    # Execute all 3 regimes x N seeds (interleaved by seed so Seed 42 finishes early across all 3 regimes)
    total_runs = len(seeds) * len(REGIMES)
    completed_count = 0
    eval_results: dict[tuple[str, int], dict[str, Any]] = {}
    trajectories: dict[tuple[str, int], list[dict[str, Any]]] = {}

    for seed in seeds:
        for regime in REGIMES:
            completed_count += 1
            run_dir = output_dir / regime.key / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            rel_run_dir = Path(_to_repo_rel_posix(run_dir))

            cfg = _build_run_config(
                base_cfg,
                generations=effective_generations,
                seed=seed,
                device=str(device),
            )
            cfg.observer.lambda_epi = regime.lambda_epi
            cfg.observer.lambda_prag = regime.lambda_prag
            cfg.observer.use_eot = regime.use_eot
            cfg.observer.gamma_amb = regime.gamma_amb
            run_fp = _compute_run_config_fingerprint(cfg, regime, bar_elite_copies=args.bar_elite_copies)

            if not args.eval_only:
                if args.resume and _is_run_complete(run_dir, effective_generations, expected_fingerprint=run_fp):
                    _sanitize_run_json_paths(run_dir, config_fingerprint=run_fp)
                    print(
                        f"\n[{completed_count}/{total_runs}] SKIP already complete: {regime.key} seed={seed}",
                        flush=True,
                    )
                else:
                    print(
                        f"\n[{completed_count}/{total_runs}] RUN {regime.key} seed={seed} "
                        f"(lambda_epi={regime.lambda_epi}, lambda_prag={regime.lambda_prag}, "
                        f"use_eot={regime.use_eot}, gamma_amb={regime.gamma_amb})",
                        flush=True,
                    )

                    observer = EoTSemanticEfeObserver(
                        object_text_embeds=obj_embeds,
                        abstract_text_embeds=abs_embeds,
                        concept_labels=CONCRETE_CONCEPT_LABELS_64,
                        abstract_labels=ABSTRACT_CONTROL_LABELS_10,
                        dino_dim=shared_encoder.dino_dim,
                        clip_dim=shared_encoder.clip_dim,
                        lambda_epi=regime.lambda_epi,
                        lambda_prag=regime.lambda_prag,
                        use_eot=regime.use_eot,
                        epistemic_kernel=cfg.observer.epistemic_kernel,
                        tau=cfg.observer.tau,
                        gamma_amb=regime.gamma_amb,
                        num_features=cfg.observer.rff_dim,
                        lengthscales=cfg.observer.rff_lengthscales,
                        prior_precision=cfg.observer.prior_precision,
                        sigma0_sq=cfg.observer.sigma0_sq,
                        alpha_jit=cfg.encoder.alpha_jit,
                        cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
                        seed=seed,
                        device=device,
                    )

                    # C4: Never resume from a stale checkpoint whose config_fingerprint mismatches
                    # run_fp, and never stamp run_fp onto stale results.
                    fp_mismatch = False
                    _summary_path = run_dir / "summary.json"
                    if _summary_path.exists():
                        try:
                            _old_fp = json.loads(_summary_path.read_text(encoding="utf-8")).get(
                                "config_fingerprint"
                            )
                            if _old_fp != run_fp:
                                fp_mismatch = True
                        except Exception:
                            fp_mismatch = True
                    effective_resume = bool(args.resume) and not fp_mismatch

                    runner = BranchingEvolutionRunner(
                        cfg=cfg,
                        output_dir=rel_run_dir if (REPO_ROOT / rel_run_dir).resolve() == run_dir.resolve() and Path.cwd().resolve() == REPO_ROOT.resolve() else run_dir,
                        lambda_prag=regime.lambda_prag,
                        tau=cfg.observer.tau,
                        gamma_amb=regime.gamma_amb,
                        margin_threshold=cfg.branching.margin_threshold,
                        elites_per_niche=cfg.branching.elites_per_niche,
                        max_frontier_size=cfg.branching.max_frontier_size,
                        branch_interval=cfg.branching.branch_interval,
                        branch_inject_count=cfg.branching.branch_inject_count,
                        branch_children_per_parent=cfg.branching.branch_children_per_parent,
                        encoder=shared_encoder,
                        observer=observer,
                        resume=effective_resume,
                        config_fingerprint=run_fp,
                        bar_elite_copies=args.bar_elite_copies,
                    )
                    runner.run(
                        verbose=True,
                        render_showcase=False,
                    )
                    _sanitize_run_json_paths(run_dir, config_fingerprint=run_fp)

            # Immediately run uniform 2v/5v EoT, multi-scale, u_detail_eot, clone & Kumar UFR audit
            eval_results[(regime.key, seed)] = evaluate_run_uniformly(
                regime=regime,
                seed=seed,
                run_dir=run_dir,
                encoder=shared_encoder,
                obj_embeds=obj_embeds,
                abs_embeds=abs_embeds,
                critic_cache=critic_cache,
                text_cache=text_cache,
                ufr_sweeps=args.ufr_sweeps,
                force_reval=args.force_reval,
                device=device,
                clip_model_name=clip_model_name,
                heldout_offsets=heldout_offsets,
            )
            trajectories[(regime.key, seed)] = _load_jsonl(run_dir / "metrics.jsonl")

    curves_path = output_dir / "phase10_ablation_curves.png"
    showcase_seed = 42 if 42 in seeds else seeds[0]
    showcase_path = output_dir / f"phase10_ablation_showcases_seed{showcase_seed}.png"

    # Aggregate results -> summary.json & summary.csv
    print(f"\nAggregating {len(seeds)}-seed x {len(REGIMES)}-regime results -> summary.json & summary.csv...", flush=True)
    full_summary = aggregate_results(
        eval_results=eval_results,
        trajectories=trajectories,
        seeds=seeds,
        generations=effective_generations,
        output_dir=output_dir,
        curves_path=curves_path,
        showcase_path=showcase_path,
        base_cfg=base_cfg,
        heldout_offsets=heldout_offsets,
        bar_elite_copies=args.bar_elite_copies,
    )

    # Generate publication-grade figures
    print(f"Generating 4-panel ablation curves -> {_to_repo_rel_posix(curves_path)}", flush=True)
    generate_ablation_curves_figure(full_summary, curves_path)

    print(f"Generating Seed {showcase_seed} Top-8 256x256 showcase -> {_to_repo_rel_posix(showcase_path)}", flush=True)
    generate_seed42_showcase_figure(
        output_dir=output_dir,
        eval_results=eval_results,
        save_path=showcase_path,
        seed=showcase_seed,
        tile_size=256,
        top_k=8,
        device=device,
    )

    total_elapsed = time.perf_counter() - t_all
    print(f"\n=== Phase 10E Controlled {len(seeds)}-Seed Ablation Complete in {total_elapsed / 60.0:.2f} min ===", flush=True)
    print(f"Summary JSON : {_to_repo_rel_posix(output_dir / 'summary.json')}", flush=True)
    print(f"Summary CSV  : {_to_repo_rel_posix(output_dir / 'summary.csv')}", flush=True)
    print(f"Curves PNG   : {_to_repo_rel_posix(curves_path)}", flush=True)
    print(f"Showcase PNG : {_to_repo_rel_posix(showcase_path)}", flush=True)


if __name__ == "__main__":
    main()

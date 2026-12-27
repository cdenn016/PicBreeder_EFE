r"""Analysis of the nearest-neighbor clone-control runs (``scripts/run_knn_clone_control.py``).

Every quantity is recomputed from the winner archive stored in each run's final checkpoint,
``archive_embeddings`` of shape ``(N, d)`` with ``N = 2400`` and ``d = 384`` and the generation of
each winner. For each run:

``koleo_raw``        the Table 1 statistic, $\frac{1}{S}\sum_i \log(\min_{j \ne i}\|z_i - z_j\|_2 + \epsilon)$
                     with $\epsilon = 10^{-6}$ on the strided $S = 2048$ subsample, in float64. An
                     exact copy contributes $\log \epsilon = -13.8$.
``copies``           subsample points whose nearest neighbor is an exact copy.
``koleo_distinct``   the same statistic after one member of each group of exact copies is kept.
``koleo_all_rows``   the statistic of ``koleo_raw`` on all $N$ winners. The subsample separates some copies
                     from their originals, so on an archive with copies ``koleo_raw`` lies above it.
``median_nn``        median nearest-neighbor distance of the subsample, which no floor enters.
``repeat_winners``   winners of the full archive that equal an earlier winner exactly.
``late_revisits``    winners of generations $g \ge 10$ whose cosine similarity to a winner of
                     generation $\le g - 10$ exceeds 0.95 (2,280 late winners per run).
``effective_rank``   Roy-Vetterli effective rank of the archive covariance.
``final_pop_clip_erank``, ``final_pop_dinov2_erank``
                     effective rank of the final population (48 images) under frozen CLIP
                     ViT-B/32 and DINOv2-S/14, read from ``eval_summary.json`` for the stored
                     runs and from ``final_population_eval.json`` for the new ones
                     (``scripts/eval_knn_clone_control_final_population.py``).
``final_pop_shift_sens``
                     mean over the final population of the shift variance
                     $\frac{1}{V}\sum_v \lVert z^{(v)} - \bar z \rVert^2$ under DINOv2-S/14 with $V = 2$ views
                     shifted by at most one pixel (``final_mean_jitter_var`` in the same two files).

Comparisons are paired over the ten seeds with the exact two-sided sign-flip test and a paired-t
interval (``efe_picbreeder.stats``). The primary family was fixed before the runs finished: the
stored RFF-BLR runs against ``knn_k15_clones_barred`` and against ``knn_k1_clones_eligible``, and
``rff_blr_clones_barred`` against ``knn_k15_clones_barred``, each on ``koleo_raw`` and on
``late_revisits``, six tests with a Holm correction. Everything else is descriptive.

A difference $\Delta$ in either KoLeo statistic is a log ratio of geometric-mean nearest-neighbor
distances, so $e^{\Delta}$ is the factor quoted as "times wider".
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.diagnostics import effective_rank, koleo_entropy
from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import holm_adjust, paired_comparison, sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
NEW_ARMS: list[str] = [
    "knn_k15_clones_eligible",
    "knn_k3_clones_eligible",
    "knn_k1_clones_eligible",
    "knn_k15_clones_barred",
    "knn_k3_clones_barred",
    "knn_k1_clones_barred",
    "rff_blr_clones_barred",
    # the remaining Table 1 selectors (scripts/run_knn_clone_control.py, TABLE1_SELECTORS)
    "exact_gp_clones_barred",
    "knn_k15_jitter_clones_barred",
    "rnd_replay_clones_barred",
    "rnd_no_replay_clones_barred",
    "pixel_surprisal_clones_barred",
    "pixel_surprisal_clones_eligible",
]
# Seed-42 reruns of stored regimes with clones eligible: reproduction checks only.
BRIDGE_ARMS: dict[str, str] = {
    "knn_k15_jitter_clones_eligible": "knn_k15_jitter_stored",
    "rnd_no_replay_clones_eligible": "rnd_no_replay_stored",
    "rnd_replay_clones_eligible": "rnd_replay_stored",
    "exact_gp_clones_eligible": "exact_gp_stored",
}
# label -> regime folder of the stored Table 1 runs
STORED_ARMS: dict[str, str] = {
    "rff_blr_stored": "full_rff_blr",
    "exact_gp_stored": "full_exact_gp",
    "rnd_replay_stored": "full_ensemble_replay",
    "knn_k15_stored": "baseline_b_asal_knn",
    "knn_k15_jitter_stored": "baseline_b_asal_knn_jitter",
    "rnd_no_replay_stored": "baseline_c_no_replay",
}
# The stored pixel-surprisal archive is in pixel space; its clones-eligible arm is rerun instead, with
# the winners re-encoded in DINOv2 space, and compared with the stored summary of that re-encoding.
PIXEL_STORED_REGIME = "baseline_a_pixel_surprisal"
METRICS: list[tuple[str, bool]] = [  # (name, higher_is_better)
    ("koleo_raw", True),
    ("koleo_distinct", True),
    ("koleo_all_rows", True),
    ("median_nn", True),
    ("effective_rank", True),
    ("late_revisits", False),
    ("repeat_winners", False),
    ("final_pop_clip_erank", True),
    ("final_pop_dinov2_erank", True),
    ("final_pop_shift_sens", False),
]
PRIMARY: list[tuple[str, str, str]] = [  # (arm a, arm b, metric)
    ("rff_blr_stored", "knn_k15_clones_barred", "koleo_raw"),
    ("rff_blr_stored", "knn_k1_clones_eligible", "koleo_raw"),
    ("rff_blr_clones_barred", "knn_k15_clones_barred", "koleo_raw"),
    ("rff_blr_stored", "knn_k15_clones_barred", "late_revisits"),
    ("rff_blr_stored", "knn_k1_clones_eligible", "late_revisits"),
    ("rff_blr_clones_barred", "knn_k15_clones_barred", "late_revisits"),
]
DESCRIPTIVE_PAIRS: list[tuple[str, str]] = [
    ("rff_blr_stored", "knn_k15_clones_eligible"),
    ("rff_blr_stored", "knn_k3_clones_eligible"),
    ("rff_blr_stored", "knn_k1_clones_eligible"),
    ("rff_blr_stored", "knn_k15_clones_barred"),
    ("rff_blr_stored", "knn_k3_clones_barred"),
    ("rff_blr_stored", "knn_k1_clones_barred"),
    ("rff_blr_clones_barred", "knn_k15_clones_barred"),
    ("rff_blr_clones_barred", "knn_k3_clones_barred"),
    ("rff_blr_clones_barred", "knn_k1_clones_barred"),
    ("rff_blr_clones_barred", "rff_blr_stored"),
    ("exact_gp_stored", "knn_k15_clones_barred"),
    ("exact_gp_stored", "knn_k1_clones_eligible"),
    ("knn_k15_clones_barred", "knn_k15_clones_eligible"),
    ("knn_k3_clones_barred", "knn_k3_clones_eligible"),
    ("knn_k1_clones_barred", "knn_k1_clones_eligible"),
    ("knn_k1_clones_eligible", "knn_k15_clones_eligible"),
    ("knn_k1_clones_barred", "knn_k15_clones_barred"),
]
# Clone-free Table 1: the selector against each of the other selectors, all with clones barred.
# Holm-adjusted over its ten tests; fixed before the five new barred arms were run.
TABLE1_FAMILY: list[tuple[str, str, str]] = [
    ("rff_blr_clones_barred", other, metric)
    for metric in ("koleo_raw", "late_revisits")
    for other in ("exact_gp_clones_barred", "knn_k15_jitter_clones_barred", "rnd_replay_clones_barred",
                  "rnd_no_replay_clones_barred", "pixel_surprisal_clones_barred")
]
TABLE1_PAIRS: list[tuple[str, str]] = [
    ("exact_gp_clones_barred", "exact_gp_stored"),
    ("knn_k15_jitter_clones_barred", "knn_k15_jitter_stored"),
    ("rnd_replay_clones_barred", "rnd_replay_stored"),
    ("rnd_no_replay_clones_barred", "rnd_no_replay_stored"),
    ("pixel_surprisal_clones_barred", "pixel_surprisal_clones_eligible"),
    ("rff_blr_clones_barred", "exact_gp_clones_barred"),
    ("rff_blr_clones_barred", "knn_k15_jitter_clones_barred"),
    ("rff_blr_clones_barred", "rnd_replay_clones_barred"),
    ("rff_blr_clones_barred", "rnd_no_replay_clones_barred"),
    ("rff_blr_clones_barred", "pixel_surprisal_clones_barred"),
    ("knn_k15_clones_barred", "exact_gp_clones_barred"),
    ("knn_k15_clones_barred", "knn_k15_jitter_clones_barred"),
    ("knn_k15_clones_barred", "rnd_replay_clones_barred"),
    ("knn_k15_clones_barred", "rnd_no_replay_clones_barred"),
    ("knn_k15_clones_barred", "pixel_surprisal_clones_barred"),
]

ZERO_SQ: float = 64.0 * float(torch.finfo(torch.float64).eps)  # the zero threshold of metrics._koleo_from_unit


def _nn_dist(z: torch.Tensor) -> torch.Tensor:
    r"""Nearest-neighbor Euclidean distance of unit rows ``z`` ``(S, d)``, float64, zero for exact copies."""
    d_sq = (2.0 - 2.0 * (z @ z.T)).clamp(min=0.0)  # (S, S)
    d_sq = torch.where(d_sq <= ZERO_SQ, torch.zeros_like(d_sq), d_sq)
    d_sq.fill_diagonal_(float("inf"))
    return d_sq.min(dim=1).values.sqrt()


@torch.no_grad()
def archive_metrics(
    embeddings: torch.Tensor,
    gens: list[int],
    *,
    eps: float = 1e-6,
    max_samples: int = 2048,
    min_gen_gap: int = 10,
    cos_threshold: float = 0.95,
) -> dict[str, float]:
    """All per-run quantities from one winner archive ``embeddings`` ``(N, d)`` and its generations."""
    n = int(embeddings.shape[0])
    gens_t = torch.tensor(list(gens), dtype=torch.long)
    if int(gens_t.shape[0]) != n:
        raise ValueError(f"archive has {n} rows but {int(gens_t.shape[0])} generation labels")

    idx = torch.linspace(0, n - 1, steps=max_samples).long() if n > max_samples else torch.arange(n)
    z = F.normalize(embeddings.index_select(0, idx).double(), p=2, dim=-1, eps=1e-12)  # (S, d)
    nn = _nn_dist(z)
    koleo_raw = float(torch.log(nn + eps).mean().item())
    z_distinct = torch.unique(z, dim=0)  # (S', d)
    nn_distinct = _nn_dist(z_distinct)

    # Whole archive: exact repeats of an earlier winner, and the generation gap to the latest original.
    zf = F.normalize(embeddings.double(), p=2, dim=-1, eps=1e-12)  # (N, d)
    d_sq = (2.0 - 2.0 * (zf @ zf.T)).clamp(min=0.0)
    same = d_sq <= ZERO_SQ
    nn_all = torch.where(same, torch.zeros_like(d_sq), d_sq).fill_diagonal_(float("inf")).min(dim=1).values.sqrt()  # (N,)
    earlier = torch.tril(torch.ones(n, n, dtype=torch.bool), diagonal=-1)  # j < i
    same_earlier = same & earlier
    is_repeat = same_earlier.any(dim=1)
    latest_orig = torch.where(same_earlier, torch.arange(n).unsqueeze(0).expand(n, n), torch.full((n, n), -1)).max(dim=1).values
    gaps = gens_t[is_repeat] - gens_t[latest_orig[is_repeat]]

    # Late revisits, as EvolutionRunner logs them (float32, strict > threshold).
    z32 = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
    sims = z32 @ z32.T  # (N, N)
    old = gens_t.unsqueeze(0) <= (gens_t.unsqueeze(1) - int(min_gen_gap))  # [i, j]: j is at least min_gen_gap older
    hit = (sims > cos_threshold) & old
    late = gens_t >= int(min_gen_gap)
    late_revisit = hit.any(dim=1) & late
    late_exact = (same & old).any(dim=1) & late

    return {
        "koleo_raw": koleo_raw,
        "koleo_repo": float(koleo_entropy(embeddings, eps=eps, max_samples=max_samples)),
        "copies": float(int((nn == 0).sum().item())),
        "koleo_distinct": float(torch.log(nn_distinct + eps).mean().item()),
        "distinct_points": float(int(z_distinct.shape[0])),
        "copies_after_dedup": float(int((nn_distinct == 0).sum().item())),
        "koleo_all_rows": float(torch.log(nn_all + eps).mean().item()),
        "median_nn": float(nn.median().item()),
        "median_nn_distinct": float(nn_distinct.median().item()),
        "effective_rank": float(effective_rank(embeddings)),
        "repeat_winners": float(int(is_repeat.sum().item())),
        "repeat_gap1": float(int((gaps == 1).sum().item())),
        "repeat_gap2to9": float(int(((gaps >= 2) & (gaps <= 9)).sum().item())),
        "repeat_gap10plus": float(int((gaps >= 10).sum().item())),
        "late_winners": float(int(late.sum().item())),
        "late_revisits": float(int(late_revisit.sum().item())),
        "late_revisits_exact_copy": float(int(late_exact.sum().item())),
    }


def _load_archive(run_dir: Path, generations: int) -> tuple[torch.Tensor, list[int]]:
    """The winner archive in DINOv2 space: the re-encoded one for a pixel-space run, else the checkpoint's."""
    uniform = run_dir / "uniform_dinov2_archive.pt"
    if uniform.exists():
        blob = torch.load(uniform, map_location="cpu", weights_only=True)
        return blob["archive_embeddings"], [int(g) for g in blob["archive_gens"]]
    ckpt = torch.load(run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt", map_location="cpu", weights_only=True)
    return ckpt["archive_embeddings"], [int(g) for g in ckpt["archive_gens"]]


def _mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "sd": sample_sd(values), "min": float(np.min(values)), "max": float(np.max(values))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--control-dir", type=str, default="outputs/paper1/knn_clone_control_10seed")
    parser.add_argument("--stored-dir", type=str, default="outputs/paper1/ablations_10seed")
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(4)

    control_dir = (REPO_ROOT / args.control_dir) if not Path(args.control_dir).is_absolute() else Path(args.control_dir)
    stored_dir = (REPO_ROOT / args.stored_dir) if not Path(args.stored_dir).is_absolute() else Path(args.stored_dir)
    seeds = [int(s) for s in args.seeds]

    per_run: dict[str, dict[int, dict[str, float]]] = {}
    missing: list[str] = []
    archives: dict[tuple[str, int], torch.Tensor] = {}

    def _add(label: str, run_dir: Path, seed: int) -> None:
        if not (run_dir / "checkpoints" / f"gen_{args.generations - 1:04d}.pt").exists():
            missing.append(f"{label} seed {seed}")
            return
        emb, gens = _load_archive(run_dir, args.generations)
        archives[(label, seed)] = emb
        m = archive_metrics(emb, gens)
        summary_path = run_dir / "run_summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            m["clone_winners"] = float(s["clone_winners_total"])
            m["clones_carried"] = float(s["clones_in_population_total"])
        for eval_name in ("final_population_eval.json", "eval_summary.json"):
            eval_path = run_dir / eval_name
            if eval_path.exists():
                ev = json.loads(eval_path.read_text(encoding="utf-8"))
                m["final_pop_clip_erank"] = float(ev["clip_effective_rank"])
                m["final_pop_dinov2_erank"] = float(ev["dinov2_effective_rank"])
                if "final_mean_jitter_var" in ev:
                    m["final_pop_shift_sens"] = float(ev["final_mean_jitter_var"])
                break
        per_run.setdefault(label, {})[seed] = m

    for label, regime in STORED_ARMS.items():
        for seed in seeds:
            _add(label, stored_dir / "runs" / f"{regime}_seed{seed}", seed)
    for arm in NEW_ARMS:
        for seed in seeds:
            _add(arm, control_dir / "runs" / f"{arm}_seed{seed}", seed)
    missing = [m for m in missing if not m.startswith(tuple(BRIDGE_ARMS))]

    complete = [a for a, runs in per_run.items() if all(s in runs for s in seeds)]

    # Reproduction checks against the stored Table 1 runs.
    bridge: dict[str, Any] = {}
    knn_equal = [
        bool(torch.equal(archives[("knn_k15_clones_eligible", s)], archives[("knn_k15_stored", s)]))
        for s in seeds
        if ("knn_k15_clones_eligible", s) in archives and ("knn_k15_stored", s) in archives
    ]
    bridge["knn_k15_eligible_bitwise_equal_to_stored"] = {"seeds_checked": len(knn_equal), "seeds_equal": int(sum(knn_equal))}
    rff_bridge = control_dir / "runs" / "rff_blr_clones_eligible_seed42"
    if (rff_bridge / "checkpoints" / f"gen_{args.generations - 1:04d}.pt").exists() and ("rff_blr_stored", 42) in archives:
        emb, _ = _load_archive(rff_bridge, args.generations)
        bridge["rff_blr_eligible_seed42_bitwise_equal_to_stored"] = bool(torch.equal(emb, archives[("rff_blr_stored", 42)]))
    for arm, stored_label in BRIDGE_ARMS.items():
        run_dir = control_dir / "runs" / f"{arm}_seed42"
        if (run_dir / "checkpoints" / f"gen_{args.generations - 1:04d}.pt").exists() and (stored_label, 42) in archives:
            emb, bridge_gens = _load_archive(run_dir, args.generations)
            ref = archives[(stored_label, 42)]
            same_shape = tuple(emb.shape) == tuple(ref.shape)
            bridge[f"{arm}_seed42"] = {
                "bitwise_equal_to_stored": bool(same_shape and torch.equal(emb, ref)),
                "max_abs_diff": float((emb.double() - ref.double()).abs().max()) if same_shape else math.nan,
                "koleo_raw_rerun": float(archive_metrics(emb, bridge_gens)["koleo_raw"]),
                "koleo_raw_stored": float(per_run[stored_label][42]["koleo_raw"]),
            }
    pixel_checks: list[dict[str, float]] = []
    for seed in seeds:
        rerun = control_dir / "runs" / f"pixel_surprisal_clones_eligible_seed{seed}"
        stored = stored_dir / "runs" / f"{PIXEL_STORED_REGIME}_seed{seed}"
        ck_name = f"gen_{args.generations - 1:04d}.pt"
        if not ((rerun / "checkpoints" / ck_name).exists() and (stored / "checkpoints" / ck_name).exists()):
            continue
        a = torch.load(rerun / "checkpoints" / ck_name, map_location="cpu", weights_only=True)["archive_embeddings"]
        b = torch.load(stored / "checkpoints" / ck_name, map_location="cpu", weights_only=True)["archive_embeddings"]
        row = {"seed": float(seed), "pixel_archive_bitwise_equal": float(tuple(a.shape) == tuple(b.shape) and torch.equal(a, b))}
        uni = stored / "uniform_dinov2_archive.json"
        if uni.exists() and (rerun / "uniform_dinov2_archive.pt").exists():
            # the stored summary came from IncrementalArchiveStats fed generation by generation (float32
            # normalized rows); the same object is fed the rerun's re-encoded winners
            ref = json.loads(uni.read_text(encoding="utf-8"))
            emb_u, gens_u = _load_archive(rerun, args.generations)
            gens_t = torch.tensor(gens_u)
            stats = IncrementalArchiveStats(dim=int(emb_u.shape[1]), initial_capacity=256)
            for g in sorted(set(gens_u)):
                stats.append(emb_u[gens_t == g], gen=int(g))
            row["abs_diff_dinov2_effective_rank"] = abs(float(stats.effective_rank()) - float(ref["uniform_archive_dinov2_effective_rank"]))
            row["abs_diff_dinov2_pairwise_cos_dist"] = abs(
                float(stats.mean_pairwise_cosine_distance()) - float(ref["uniform_archive_dinov2_pairwise_cos_dist"])
            )
            # The stored spacing summaries were written on 2026-12-11, before the spacing function was
            # changed (commits 9bf6316 and c0096b1), so this difference is expected to be nonzero on an
            # archive with exact copies even when the embeddings are identical.
            row["abs_diff_dinov2_koleo"] = abs(float(stats.koleo_entropy()) - float(ref["uniform_archive_dinov2_koleo_entropy"]))
        pixel_checks.append(row)
    if pixel_checks:
        bridge["pixel_surprisal_eligible_vs_stored"] = {
            "seeds_checked": len(pixel_checks),
            "pixel_archives_bitwise_equal": int(sum(r["pixel_archive_bitwise_equal"] for r in pixel_checks)),
            "max_abs_diff_dinov2_effective_rank": max((r.get("abs_diff_dinov2_effective_rank", 0.0) for r in pixel_checks), default=math.nan),
            "max_abs_diff_dinov2_pairwise_cos_dist": max((r.get("abs_diff_dinov2_pairwise_cos_dist", 0.0) for r in pixel_checks), default=math.nan),
            "max_abs_diff_dinov2_koleo_vs_stored_summary_of_earlier_function": max((r.get("abs_diff_dinov2_koleo", 0.0) for r in pixel_checks), default=math.nan),
        }
    koleo_check = max(
        abs(m["koleo_raw"] - m["koleo_repo"]) for runs in per_run.values() for m in runs.values()
    )
    bridge["max_abs_diff_koleo_raw_vs_repo_function"] = float(koleo_check)

    keys = sorted({k for runs in per_run.values() for m in runs.values() for k in m})
    aggregates: dict[str, dict[str, dict[str, float]]] = {}
    for arm in complete:
        aggregates[arm] = {
            k: _mean_sd([per_run[arm][s][k] for s in seeds]) for k in keys if all(k in per_run[arm][s] for s in seeds)
        }
        aggregates[arm]["totals"] = {
            k: float(sum(per_run[arm][s][k] for s in seeds))
            for k in ("late_revisits", "late_revisits_exact_copy", "late_winners", "repeat_winners", "repeat_gap1",
                      "repeat_gap2to9", "repeat_gap10plus", "copies")
        }
        if all("clone_winners" in per_run[arm][s] for s in seeds):
            aggregates[arm]["totals"]["clone_winners"] = float(sum(per_run[arm][s]["clone_winners"] for s in seeds))
            aggregates[arm]["totals"]["clones_carried"] = float(sum(per_run[arm][s]["clones_carried"] for s in seeds))

    def _compare(a: str, b: str, metric: str, higher: bool) -> dict[str, Any] | None:
        if a not in complete or b not in complete:
            return None
        if any(metric not in per_run[arm][s] for arm in (a, b) for s in seeds):
            return None
        xa = [per_run[a][s][metric] for s in seeds]
        xb = [per_run[b][s][metric] for s in seeds]
        out = paired_comparison(xa, xb, higher_is_better=higher)
        if metric.startswith("koleo"):
            out["distance_ratio_exp_mean_diff"] = float(math.exp(out["mean_diff"]))
        return out

    higher = dict(METRICS)
    primary: dict[str, Any] = {}
    for a, b, metric in PRIMARY:
        res = _compare(a, b, metric, higher[metric])
        if res is not None:
            primary[f"{a} - {b} | {metric}"] = res
    if primary:
        adj = holm_adjust({k: float(v["p_two_sided"]) for k, v in primary.items()})
        for k, v in primary.items():
            v["p_holm"] = adj[k]

    table1: dict[str, Any] = {}
    for a, b, metric in TABLE1_FAMILY:
        res = _compare(a, b, metric, higher[metric])
        if res is not None:
            table1[f"{a} - {b} | {metric}"] = res
    if table1:
        adj = holm_adjust({k: float(v["p_two_sided"]) for k, v in table1.items()})
        for k, v in table1.items():
            v["p_holm"] = adj[k]
    table1_descriptive: dict[str, Any] = {}
    for a, b in TABLE1_PAIRS:
        for metric, hib in METRICS:
            res = _compare(a, b, metric, hib)
            if res is not None:
                table1_descriptive[f"{a} - {b} | {metric}"] = res

    descriptive: dict[str, Any] = {}
    for a, b in DESCRIPTIVE_PAIRS:
        for metric, hib in METRICS:
            res = _compare(a, b, metric, hib)
            if res is not None:
                descriptive[f"{a} - {b} | {metric}"] = res

    result = {
        "seeds": seeds,
        "generations": int(args.generations),
        "complete_arms": complete,
        "missing_runs": missing,
        "reproduction_checks": bridge,
        "aggregates": aggregates,
        "primary_family": primary,
        "descriptive_comparisons": descriptive,
        "table1_clone_free_family": table1,
        "table1_descriptive_comparisons": table1_descriptive,
        "per_run": {arm: {str(s): m for s, m in runs.items()} for arm, runs in per_run.items()},
    }
    out_path = control_dir / "analysis.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_provenance(
        out_path,
        build_provenance(
            {"seeds": seeds, "generations": int(args.generations), "primary": PRIMARY, "pairs": DESCRIPTIVE_PAIRS},
            repo_root=REPO_ROOT,
        ),
    )

    # Console report.
    print(f"complete arms: {len(complete)}; missing runs: {len(missing)}")
    print(f"reproduction checks: {json.dumps(bridge)}")
    cols = ["koleo_raw", "copies", "koleo_distinct", "koleo_all_rows", "median_nn", "effective_rank", "repeat_winners", "clone_winners",
            "final_pop_clip_erank", "final_pop_dinov2_erank", "final_pop_shift_sens"]
    print("\n| arm | " + " | ".join(cols) + " | late revisits (total / 22800) | of which exact copies |")
    print("|" + " --- |" * (len(cols) + 3))
    for arm in list(STORED_ARMS) + NEW_ARMS:
        if arm not in aggregates:
            continue
        ag = aggregates[arm]
        cells = [f"{ag[c]['mean']:.3f} +/- {ag[c]['sd']:.3f}" if c in ag else "n/a" for c in cols]
        tot = ag["totals"]
        print(
            f"| {arm} | " + " | ".join(cells)
            + f" | {tot['late_revisits']:.0f} / {tot['late_winners']:.0f} | {tot['late_revisits_exact_copy']:.0f} |"
        )
    print("\nPrimary family (Holm over six):")
    for k, v in primary.items():
        extra = f", ratio {v['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in v else ""
        print(
            f"  {k}: mean diff {v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]{extra}, "
            f"a better on {v['a_wins']}/{v['n']}, p={v['p_two_sided']:.4f}, Holm p={v['p_holm']:.4f}"
        )
    print("\nDescriptive comparisons (unadjusted):")
    for k, v in descriptive.items():
        extra = f", ratio {v['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in v else ""
        print(
            f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f}, diff {v['mean_diff']:+.4f} "
            f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]{extra}, a better {v['a_wins']}/{v['n']}, "
            f"ties {v['ties']}, p={v['p_two_sided']:.4f}"
        )
    print(f"\nClone-free Table 1 family (Holm over {len(table1)}):")
    for k, v in table1.items():
        extra = f", ratio {v['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in v else ""
        print(
            f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f}, diff {v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]{extra}, "
            f"a better on {v['a_wins']}/{v['n']}, p={v['p_two_sided']:.4f}, Holm p={v['p_holm']:.4f}"
        )
    print("\nClone-free Table 1, descriptive comparisons (unadjusted):")
    for k, v in table1_descriptive.items():
        extra = f", ratio {v['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in v else ""
        print(
            f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f}, diff {v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]{extra}, "
            f"a better {v['a_wins']}/{v['n']}, ties {v['ties']}, p={v['p_two_sided']:.4f}"
        )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

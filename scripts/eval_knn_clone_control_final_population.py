r"""Final-population DINOv2 and CLIP metrics for the clone-control runs.

Repeats the "uniform independent semantic evaluation" of ``scripts/run_ablations.py`` on the runs
written by ``scripts/run_knn_clone_control.py``: the final population of each run (48 genomes) is
rendered, encoded with frozen DINOv2-S/14 and frozen CLIP ViT-B/32 (bf16 on CPU, as in the
harness), and summarized by the mean pairwise cosine distance, the KoLeo statistic and the
Roy-Vetterli effective rank

$$\mathrm{erank}(Z) = \exp\Big(-\sum_i p_i \log p_i\Big), \qquad p_i = \sigma_i / \textstyle\sum_j \sigma_j,$$

of the embedding matrix $Z \in \mathbb{R}^{48 \times d}$. One ``final_population_eval.json`` is
written per run directory. Where a stored Table 1 run exists for the same arm and seed (the k = 15
clones-eligible arm and the RFF-BLR seed-42 bridge), the stored ``eval_summary.json`` values are
compared and the largest absolute difference is reported.

A ``final_population_eval.json`` from an earlier evaluation is kept: the values it holds are compared
with the new ones, metrics it lacks are added, and the script stops when a value differs.

No model is downloaded: the script sets ``HF_HUB_OFFLINE=1`` and fails if the encoders are not in
the local cache.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any


def _early_threads(argv: list[str], default: int = 8) -> int:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


_THREADS = _early_threads(sys.argv)
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(_THREADS)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn import CPPNRenderer
from efe_picbreeder.diagnostics import effective_rank, koleo_entropy
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.diagnostics.metrics import mean_pairwise_cosine_distance
from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder

REPO_ROOT = Path(__file__).resolve().parent.parent
# new arm -> stored Table 1 regime with identical settings
STORED_TWIN: dict[str, str] = {
    "knn_k15_clones_eligible": "baseline_b_asal_knn",
    "rff_blr_clones_eligible": "full_rff_blr",
    "pixel_surprisal_clones_eligible": "baseline_a_pixel_surprisal",
    "knn_k15_jitter_clones_eligible": "baseline_b_asal_knn_jitter",
    "rnd_no_replay_clones_eligible": "baseline_c_no_replay",
    "rnd_replay_clones_eligible": "full_ensemble_replay",
    "exact_gp_clones_eligible": "full_exact_gp",
}
COMPARED_KEYS: tuple[str, ...] = (
    "dinov2_pairwise_cos_dist",
    "dinov2_koleo_entropy",
    "dinov2_effective_rank",
    "clip_pairwise_cos_dist",
    "clip_koleo_entropy",
    "clip_effective_rank",
    "final_mean_jitter_var",
)
# Largest difference, relative or absolute, at which two evaluations of one population count as equal.
# A repeated evaluation differed by at most 1.8e-5.
EVALUATION_TOLERANCE: float = 1e-4


@torch.no_grad()
def population_metrics(embeddings: torch.Tensor, prefix: str) -> dict[str, float]:
    """Diversity metrics of an embedding matrix of shape ``(P, d)`` after row normalization."""
    z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)  # (P, d), unit rows
    return {
        f"{prefix}_pairwise_cos_dist": float(mean_pairwise_cosine_distance(z)),
        f"{prefix}_koleo_entropy": float(koleo_entropy(z)),
        f"{prefix}_effective_rank": float(effective_rank(z)),
    }


def add_to_earlier_evaluation(path: Path, metrics: dict[str, Any]) -> dict[str, float] | None:
    """Write ``metrics`` to ``path`` and keep every value the file already holds.

    Returns the absolute differences from the earlier values, or ``None`` if there was no file. The
    process stops, and the file stays as it is, when a value differs by more than ``EVALUATION_TOLERANCE``.
    """
    earlier: dict[str, Any] | None = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    diffs: dict[str, float] = {}
    for key, old in (earlier or {}).items():
        new = metrics.get(key, old)
        if isinstance(old, float):
            equal = math.isclose(new, old, rel_tol=EVALUATION_TOLERANCE, abs_tol=EVALUATION_TOLERANCE)
            diffs[key] = abs(new - old)
        else:
            equal = new == old
        if not equal:
            raise SystemExit(
                f"{path} holds {key} = {old}, but this evaluation gives {new}. The file was not changed. "
                "If the run was repeated since, move the old file away and start again."
            )
    merged = {**metrics, **(earlier or {})}
    if merged != earlier:
        path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return None if earlier is None else diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--control-dir", type=str, default="outputs/paper1/knn_clone_control_10seed")
    parser.add_argument("--stored-dir", type=str, default="outputs/paper1/ablations_10seed")
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))

    control_dir = (REPO_ROOT / args.control_dir) if not Path(args.control_dir).is_absolute() else Path(args.control_dir)
    stored_dir = (REPO_ROOT / args.stored_dir) if not Path(args.stored_dir).is_absolute() else Path(args.stored_dir)

    dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)
    clip = CLIPEncoder(model_name="openai/clip-vit-base-patch32", device="cpu", cpu_bf16=True)

    max_diff: dict[str, float] = {}
    max_diff_earlier: dict[str, float] = {}
    compared = compared_earlier = 0
    run_dirs = sorted(p.parent for p in (control_dir / "runs").glob("*/run_summary.json"))
    for i, run_dir in enumerate(run_dirs, start=1):
        summary: dict[str, Any] = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
        # The seed-42 bridge run predates the ``base_config`` field of ``run_summary.json``.
        base_config = summary.get("base_config") or (
            "configs/default_rff_dinov2.yaml" if str(summary["arm"]).startswith("rff_blr") else "configs/baseline_b_asal_knn.yaml"
        )
        cfg = load_config(REPO_ROOT / base_config)
        cfg.cppn.render_size = int(summary["config"]["cppn"]["render_size"])
        if cfg.to_dict()["cppn"] != summary["config"]["cppn"]:
            raise SystemExit(f"{run_dir.name}: rebuilt CPPN config differs from the stored run config")

        generations = int(summary["generations"])
        ckpt = safe_load_checkpoint(run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt", map_location="cpu")
        population = ckpt["population"]
        images = CPPNRenderer(cfg.cppn, device="cpu").render_batch(population)  # (P, 3, H, W)

        metrics: dict[str, Any] = {"arm": summary["arm"], "seed": int(summary["seed"]), "population_size": len(population)}
        metrics.update(population_metrics(dinov2.encode(images).cpu(), prefix="dinov2"))
        metrics.update(population_metrics(clip.encode(images).cpu(), prefix="clip"))
        # Shift sensitivity of the final population, measured as in ``scripts/run_ablations.py``:
        # jitter_var_i = (1/V) sum_v ||z_i^(v) - zbar_i||^2 over V = 2 views shifted by at most one pixel.
        jit_var = dinov2.encode_with_jitter(images, num_views=2, max_shift_px=1.0).jitter_var.detach().float().cpu()  # (P,)
        metrics["final_mean_jitter_var"] = float(jit_var.mean().item())
        metrics["final_max_jitter_var"] = float(jit_var.max().item())
        diffs = add_to_earlier_evaluation(run_dir / "final_population_eval.json", metrics)
        compared_earlier += diffs is not None
        for key, diff in (diffs or {}).items():
            max_diff_earlier[key] = max(max_diff_earlier.get(key, 0.0), diff)

        twin = STORED_TWIN.get(str(summary["arm"]))
        stored_path = stored_dir / "runs" / f"{twin}_seed{summary['seed']}" / "eval_summary.json" if twin else None
        if stored_path is not None and stored_path.exists():
            stored = json.loads(stored_path.read_text(encoding="utf-8"))
            compared += 1
            for key in (k for k in COMPARED_KEYS if k in stored):
                max_diff[key] = max(max_diff.get(key, 0.0), abs(float(metrics[key]) - float(stored[key])))
        print(
            f"[{i}/{len(run_dirs)}] {run_dir.name}: CLIP erank {metrics['clip_effective_rank']:.2f}, "
            f"DINOv2 erank {metrics['dinov2_effective_rank']:.2f}",
            flush=True,
        )

    check = {
        "runs_evaluated": len(run_dirs),
        "runs_compared_with_stored": compared,
        "max_abs_diff_vs_stored": max_diff,
        "runs_compared_with_earlier_evaluation": compared_earlier,
        "max_abs_diff_vs_earlier_evaluation": max_diff_earlier,
    }
    (control_dir / "final_population_eval_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()

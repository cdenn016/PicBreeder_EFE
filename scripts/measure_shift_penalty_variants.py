r"""What the shift penalty responds to, measured on stored final populations (hypothesis 8, offline part).

The selector penalizes a candidate $o$ by its shift variance. With $V = 2$ views this is
$$ \mathrm{jitter}(o) = \tfrac{1}{V}\sum_v \lVert z^{(v)} - \bar z \rVert^2
   = \tfrac14 \lVert z(o) - z(T o) \rVert^2, $$
where $T$ is the half-pixel diagonal bilinear resample of ``encoder/base.py``. On a pixel grid that
resample is a $2 \times 2$ box blur composed with a half-pixel translation, so the penalty can respond
to fine detail that a blur removes, to translation, or to both. For every genome of the final
population of the selected runs this script measures, under frozen DINOv2-S/14 in bf16, the two-view
variance $\tfrac14\lVert z(o) - z(o')\rVert^2$ for six alternative second views $o'$:

``half``      $o' = T_{1/2,1/2}\,o$, the penalty as implemented.
``shift11``   $o' = T_{1,1}\,o$, a diagonal translation by one pixel with no interpolation.
``shift10``   $o' = T_{1,0}\,o$, a horizontal translation by one pixel.
``blur``      $o' = B o$ with $B = \tfrac14(1,2,1) \otimes \tfrac14(1,2,1)$, the box blur applied forward
              and backward, which has the squared magnitude response of $T_{1/2,1/2}$ and no translation.
``alias``     $o' = \bar o$, the anti-aliased render of the same genome
              (:class:`efe_picbreeder.cppn.supersample.SupersampledRenderer`).
``half_aa``   the implemented penalty evaluated on the anti-aliased render, $\tfrac14\lVert z(\bar o) - z(T_{1/2,1/2}\bar o)\rVert^2$.

It also records two pixel-space energies relative to the image variance,
$e_{\mathrm{blur}} = \overline{(o - Bo)^2}/\mathrm{Var}(o)$ and
$e_{\mathrm{alias}} = \overline{(o - \bar o)^2}/\mathrm{Var}(o)$.

Outputs (under ``--output-dir``): ``offline_variants.pt`` with one row per individual and
``offline_variants.json`` with per-arm means, rank correlations and a log-log regression of ``half``
on ``blur`` and ``shift11``. No model is downloaded and nothing is evolved.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # all linear algebra is torch (one OpenMP runtime)
import torch.nn.functional as F

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.cppn.supersample import SupersampledRenderer
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.encoder import DINOv2Encoder
from efe_picbreeder.encoder.base import _subpixel_shift
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
DEFAULT_ARMS: list[str] = [
    "knn_k15_clones_barred",
    "knn_k15_jitter_clones_barred",
    "rff_blr_clones_barred",
    "exact_gp_clones_barred",
    "rnd_replay_clones_barred",
    "rnd_no_replay_clones_barred",
    "pixel_surprisal_clones_barred",
]
MEASURES: tuple[str, ...] = ("half", "shift11", "shift10", "blur", "alias", "half_aa", "e_blur", "e_alias")
VARIANCE_FLOOR: float = 1.0e-6


def integer_shift(images: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Translate ``(B, C, H, W)`` images by whole pixels, ``out[y, x] = in[y + dy, x + dx]``, reflecting at the border."""
    return _subpixel_shift(images, float(int(dx)), float(int(dy)))


def binomial_blur(images: torch.Tensor) -> torch.Tensor:
    r"""Zero-phase blur $B = \tfrac14(1,2,1) \otimes \tfrac14(1,2,1)$ with reflection at the border, shape preserved."""
    channels = int(images.shape[1])
    w = torch.tensor([0.25, 0.5, 0.25], dtype=images.dtype, device=images.device)
    padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
    out = F.conv2d(padded, w.view(1, 1, 1, 3).expand(channels, 1, 1, 3), groups=channels)
    return F.conv2d(out, w.view(1, 1, 3, 1).expand(channels, 1, 3, 1), groups=channels)


def two_view_variance(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    r"""$\tfrac14\lVert z_a - z_b\rVert^2$ per row, the $V = 2$ shift variance of ``encode_with_jitter``; shape ``(B,)``."""
    return 0.25 * (z_a.double() - z_b.double()).pow(2).sum(dim=-1)


def relative_energy(images: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    r"""$\overline{(o - o')^2}/\max(\mathrm{Var}(o), 10^{-6})$ per image over all pixels and channels; shape ``(B,)``."""
    a = images.double().flatten(1)
    b = other.double().flatten(1)
    var = a.var(dim=1, unbiased=False).clamp_min(VARIANCE_FLOOR)
    return (a - b).pow(2).mean(dim=1) / var


def _ranks(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x, stable=True)
    ranks = torch.empty_like(x, dtype=torch.float64)
    ranks[order] = torch.arange(1, x.numel() + 1, dtype=torch.float64)
    uniq, inv, counts = torch.unique(x, return_inverse=True, return_counts=True)
    sums = torch.zeros(uniq.numel(), dtype=torch.float64).index_add_(0, inv, ranks)
    return (sums / counts.double())[inv]


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = _ranks(a.double()), _ranks(b.double())
    da, db = ra - ra.mean(), rb - rb.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    return float((da * db).sum() / denom) if denom > 0.0 else math.nan


def partial_corr(r_xy: float, r_xz: float, r_yz: float) -> float:
    r"""$r_{xy\cdot z} = (r_{xy} - r_{xz} r_{yz}) / \sqrt{(1 - r_{xz}^2)(1 - r_{yz}^2)}$."""
    denom = math.sqrt(max(0.0, (1.0 - r_xz * r_xz) * (1.0 - r_yz * r_yz)))
    return (r_xy - r_xz * r_yz) / denom if denom > 0.0 else math.nan


def loglog_fit(y: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, floor: float = 1.0e-9) -> dict[str, float]:
    r"""Least squares of $\ln y = a + b_1 \ln x_1 + b_2 \ln x_2$ with the $R^2$ of the fit and of each single regressor."""
    ly, l1, l2 = (torch.log(v.double().clamp_min(floor)) for v in (y, x1, x2))
    ones = torch.ones_like(ly)

    def _fit(columns: list[torch.Tensor]) -> tuple[torch.Tensor, float]:
        design = torch.stack(columns, dim=1)  # (n, q)
        coef = torch.linalg.lstsq(design, ly.unsqueeze(1)).solution.squeeze(1)  # (q,)
        resid = ly - design @ coef
        total = (ly - ly.mean()).pow(2).sum()
        return coef, float(1.0 - resid.pow(2).sum() / total) if float(total) > 0.0 else math.nan

    coef, r2 = _fit([ones, l1, l2])
    _, r2_1 = _fit([ones, l1])
    _, r2_2 = _fit([ones, l2])
    return {"intercept": float(coef[0]), "b_first": float(coef[1]), "b_second": float(coef[2]),
            "r2_both": r2, "r2_first_only": r2_1, "r2_second_only": r2_2}


def measure_population(
    genomes: list[Any], renderer: CPPNRenderer, aa: SupersampledRenderer, dinov2: DINOv2Encoder
) -> dict[str, torch.Tensor]:
    """All measures for one population; every value has shape ``(P,)`` in float64."""
    point = renderer.render_batch(genomes)  # (P, 3, N, N)
    smooth = aa.render_batch(genomes)  # (P, 3, N, N)
    blurred = binomial_blur(point).clamp(0.0, 1.0)
    views = [
        point,
        _subpixel_shift(point, 0.5, 0.5),
        integer_shift(point, 1, 1),
        integer_shift(point, 1, 0),
        blurred,
        smooth,
        _subpixel_shift(smooth, 0.5, 0.5),
    ]
    p = len(genomes)
    z = dinov2.encode(torch.cat(views, dim=0)).cpu().view(len(views), p, -1)  # (7, P, d)
    return {
        "half": two_view_variance(z[0], z[1]),
        "shift11": two_view_variance(z[0], z[2]),
        "shift10": two_view_variance(z[0], z[3]),
        "blur": two_view_variance(z[0], z[4]),
        "alias": two_view_variance(z[0], z[5]),
        "half_aa": two_view_variance(z[5], z[6]),
        "e_blur": relative_energy(point, blurred),
        "e_alias": relative_energy(point, smooth),
    }


def summarize(rows: dict[str, dict[int, dict[str, torch.Tensor]]]) -> dict[str, Any]:
    """Per-arm means over seeds, pooled rank correlations and the log-log regression."""
    out: dict[str, Any] = {"per_arm": {}, "per_run_means": {}}
    pooled_all: dict[str, list[torch.Tensor]] = {m: [] for m in MEASURES}
    for arm, by_seed in rows.items():
        per_run = {m: [float(by_seed[s][m].mean()) for s in sorted(by_seed)] for m in MEASURES}
        pooled = {m: torch.cat([by_seed[s][m] for s in sorted(by_seed)]) for m in MEASURES}
        for m in MEASURES:
            pooled_all[m].append(pooled[m])
        out["per_run_means"][arm] = {m: dict(zip([str(s) for s in sorted(by_seed)], v)) for m, v in per_run.items()}
        out["per_arm"][arm] = {
            "runs": len(by_seed),
            "individuals": int(pooled["half"].numel()),
            "mean": {m: float(sum(v) / len(v)) for m, v in per_run.items()},
            "sd_over_seeds": {m: sample_sd(v) for m, v in per_run.items()},
            **_relations(pooled),
        }
    out["pooled"] = _relations({m: torch.cat(v) for m, v in pooled_all.items()})
    out["pooled"]["individuals"] = int(sum(t.numel() for t in pooled_all["half"]))
    return out


def _relations(pooled: dict[str, torch.Tensor]) -> dict[str, Any]:
    half = pooled["half"]
    rho = {m: spearman(half, pooled[m]) for m in MEASURES if m != "half"}
    rho_blur_shift = spearman(pooled["blur"], pooled["shift11"])
    top = half >= torch.quantile(half, 0.75)
    ratio = pooled["half_aa"] / half.clamp_min(1.0e-12)
    return {
        "spearman_with_half": rho,
        "spearman_blur_shift11": rho_blur_shift,
        "partial_half_blur_given_shift11": partial_corr(rho["blur"], rho["shift11"], rho_blur_shift),
        "partial_half_shift11_given_blur": partial_corr(rho["shift11"], rho["blur"], rho_blur_shift),
        "loglog_half_on_blur_and_shift11": loglog_fit(half, pooled["blur"], pooled["shift11"]),
        "ratio_of_means_half_aa_to_half": float(pooled["half_aa"].mean() / half.mean()),
        "median_individual_ratio_half_aa_to_half": float(ratio.median()),
        "top_quartile_by_half": {
            "mean_half": float(half[top].mean()),
            "mean_half_aa": float(pooled["half_aa"][top].mean()),
            "mean_alias": float(pooled["alias"][top].mean()),
            "median_e_alias": float(pooled["e_alias"][top].median()),
            "median_e_blur": float(pooled["e_blur"][top].median()),
        },
        "bottom_three_quartiles_by_half": {
            "mean_half": float(half[~top].mean()),
            "mean_half_aa": float(pooled["half_aa"][~top].mean()),
            "mean_alias": float(pooled["alias"][~top].mean()),
            "median_e_alias": float(pooled["e_alias"][~top].median()),
            "median_e_blur": float(pooled["e_blur"][~top].median()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run-dirs", type=str, nargs="+", default=["outputs/paper1/knn_clone_control_10seed"])
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/shift_penalty_control_10seed")
    parser.add_argument("--output-name", type=str, default="offline_variants")
    parser.add_argument("--arms", type=str, nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--aa-factor", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))

    run_roots = [(REPO_ROOT / d) if not Path(d).is_absolute() else Path(d) for d in args.run_dirs]
    out_dir = (REPO_ROOT / args.output_dir) if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)

    rows: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    missing: list[str] = []
    for arm in args.arms:
        for seed in args.seeds:
            run_dir = next((r / "runs" / f"{arm}_seed{seed}" for r in run_roots if (r / "runs" / f"{arm}_seed{seed}" / "run_summary.json").exists()), None)
            if run_dir is None:
                missing.append(f"{arm}_seed{seed}")
                continue
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            cfg = load_config(REPO_ROOT / summary["base_config"])
            cfg.cppn.render_size = int(summary["config"]["cppn"]["render_size"])
            generations = int(summary["generations"])
            ckpt = safe_load_checkpoint(run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt", map_location="cpu")
            renderer = CPPNRenderer(cfg.cppn, device=torch.device("cpu"))
            aa = SupersampledRenderer(renderer, factor=int(args.aa_factor), chunk_size=12)
            rows.setdefault(arm, {})[int(seed)] = measure_population(ckpt["population"], renderer, aa, dinov2)
            m = rows[arm][int(seed)]
            print(
                f"{arm} seed={seed}: half {float(m['half'].mean()):.5f}  shift11 {float(m['shift11'].mean()):.5f}  "
                f"blur {float(m['blur'].mean()):.5f}  alias {float(m['alias'].mean()):.5f}  half_aa {float(m['half_aa'].mean()):.5f}",
                flush=True,
            )

    summary_out = summarize(rows)
    summary_out["missing_runs"] = missing
    summary_out["aa_factor"] = int(args.aa_factor)
    torch.save(
        {arm: {seed: {k: v.float() for k, v in m.items()} for seed, m in by_seed.items()} for arm, by_seed in rows.items()},
        out_dir / f"{args.output_name}.pt",
    )
    out_path = out_dir / f"{args.output_name}.json"
    out_path.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    write_provenance(out_path, build_provenance({"arms": list(args.arms), "seeds": list(args.seeds), "aa_factor": int(args.aa_factor),
                                                 "run_dirs": [str(d) for d in args.run_dirs]}, repo_root=REPO_ROOT))

    print("\n| arm | " + " | ".join(MEASURES) + " |")
    print("|" + " --- |" * (len(MEASURES) + 1))
    for arm, rec in summary_out["per_arm"].items():
        print(f"| {arm} | " + " | ".join(f"{rec['mean'][m]:.5f} +/- {rec['sd_over_seeds'][m]:.5f}" for m in MEASURES) + " |")
    for label, rec in list(summary_out["per_arm"].items()) + [("pooled", summary_out["pooled"])]:
        print(f"\n{label}: Spearman with half {json.dumps({k: round(v, 3) for k, v in rec['spearman_with_half'].items()})}")
        print(f"  blur~shift11 {rec['spearman_blur_shift11']:.3f}; partial half~blur|shift11 {rec['partial_half_blur_given_shift11']:.3f}; "
              f"partial half~shift11|blur {rec['partial_half_shift11_given_blur']:.3f}")
        print(f"  log-log half on (blur, shift11): {json.dumps({k: round(v, 3) for k, v in rec['loglog_half_on_blur_and_shift11'].items()})}")
        print(f"  half_aa / half: ratio of means {rec['ratio_of_means_half_aa_to_half']:.3f}, median individual ratio {rec['median_individual_ratio_half_aa_to_half']:.3f}")
        print(f"  top quartile by half: {json.dumps({k: round(v, 5) for k, v in rec['top_quartile_by_half'].items()})}")
        print(f"  other three quartiles: {json.dumps({k: round(v, 5) for k, v in rec['bottom_three_quartiles_by_half'].items()})}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

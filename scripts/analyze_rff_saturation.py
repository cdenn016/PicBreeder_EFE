r"""Random features against the exact kernel on the stored RFF-BLR runs (hypothesis 5).

The RFF-BLR selector keeps a posterior over $p$ random-feature weights with prior precision
$\lambda$ and scores a candidate by $I(z) = \tfrac12\ln(1 + \sigma^2_{\mathrm{epi}}(z)/\sigma^2_{\mathrm{alea}})$.
In dual form its epistemic variance after $N$ conditioning points with features $\Psi$ and noise
$r_n = \sigma_0^2 + \alpha_{\mathrm{jit}}\,\mathrm{jitter}_n$ is

$$ \sigma^2_{\mathrm{epi}}(z) = \lambda^{-1} k_p(z, z) - \lambda^{-2} k_{p,N}(z)^\top A^{-1} k_{p,N}(z),
   \qquad A = \lambda^{-1} K_p + \operatorname{diag}(r), \quad K_p = \Psi\Psi^\top, $$

which is the exact Gaussian-process expression with the kernel replaced by its $p$-feature
approximation $k_p(z, z') = \psi(z)^\top\psi(z')$. One routine therefore replays both.

For each stored run, as logged by ``scripts/run_lineage_logging.py`` (all 48 candidates of every
generation with the winners flagged), the conditioning set of generation $t$ is the 16 pre-seed
stimuli and the winners of generations before $t$, so $N_t = 16 + 12t$. The candidates of
generation $t$ are scored under the exact multi-scale kernel and under
$p \in \{256, 1024, 4096, 16384\}$ features. Reported over the candidates that are not elitism
clones:

``retained``     mean of $\sigma^2_{\mathrm{epi}}(z) / (\lambda^{-1} k(z, z))$, the share of the prior
                 variance left at the candidates, beside $\max(0, 1 - N_t/p)$, what $p$ features
                 retain at a query unrelated to the conditioning points;
``spearman``     rank correlation of the random-feature score with the exact-kernel score;
``top12``        the share of the exact kernel's twelve best candidates among the random-feature
                 score's twelve best;
``score_sd``     the standard deviation of the score across candidates. Selection standardizes
                 scores within a generation, so a small spread means that the ranking rests on
                 small differences.

Reproduction check: at $p = 1024$ with the run's own feature seed the replayed epistemic variance
is compared with the value the run logged for every candidate.

Two quantities were added after the first results were seen. ``retained_ratio`` is the retained
variance under $p$ features divided by the retained variance under the exact kernel, which is the
form in which $1 - N_t/p$ can hold when the candidates are not unrelated to the archive. The clone
block describes how each scorer treats the two elitism clones of a generation, which are exact
copies of archived winners: their mean standardized score among the 48 candidates, and the expected
number of clones among the twelve winners under the runner's rule (Gumbel-top-12 on $\beta = 2$
times the standardized score), estimated by Monte Carlo and summed over the run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import torch  # linear algebra is torch; numpy is used elementwise only (one OpenMP runtime)

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.observer.exact_gp import multiscale_rbf_kernel
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
FEATURE_COUNTS: tuple[int, ...] = (256, 1024, 4096, 16384)
LENGTHSCALES: tuple[float, ...] = (0.4, 0.8, 1.4)
PRIOR_PRECISION, SIGMA0_SQ, ALPHA_JIT = 1.0, 0.05, 2.0
NUM_PRESEED = 16
# generation windows: N_t = 16 + 12 t reaches 256 at t = 20 and 1,024 at t = 84
WINDOWS: tuple[tuple[str, int, int], ...] = (("gen_1_20", 1, 20), ("gen_21_84", 21, 84), ("gen_85_199", 85, 199))


def replay_epistemic(
    kernel_cc: torch.Tensor,
    cross: Sequence[torch.Tensor],
    diag: Sequence[torch.Tensor],
    noise: torch.Tensor,
    prefix: Sequence[int],
    prior_precision: float = PRIOR_PRECISION,
) -> list[torch.Tensor]:
    r"""Epistemic variance of each query block given a growing prefix of the conditioning set.

    ``kernel_cc`` is the Gram matrix of the conditioning points ``(Nc, Nc)``, ``noise`` their noise
    variances ``(Nc,)``. Block ``t`` has cross-kernel ``cross[t]`` of shape ``(m_t, Nc)`` and prior
    diagonal ``diag[t]`` of shape ``(m_t,)`` and is conditioned on the first ``prefix[t]`` points;
    ``prefix`` must not decrease. The Cholesky factor of $A = \lambda^{-1}K + \operatorname{diag}(r)$
    is extended block by block.
    """
    lam = float(prior_precision)
    a = kernel_cc.double() / lam + torch.diag(noise.double())  # (Nc, Nc)
    nc = a.shape[0]
    chol = torch.zeros((nc, nc), dtype=torch.float64)
    done = 0
    out: list[torch.Tensor] = []
    for cross_t, diag_t, n in zip(cross, diag, prefix):
        n = int(n)
        if n < done:
            raise ValueError("prefix lengths must not decrease")
        if n > done:
            a22 = a[done:n, done:n]
            if done == 0:
                chol[:n, :n] = torch.linalg.cholesky(a22)
            else:
                b = torch.linalg.solve_triangular(chol[:done, :done], a[:done, done:n], upper=False)  # (done, n - done)
                chol[done:n, :done] = b.T
                chol[done:n, done:n] = torch.linalg.cholesky(a22 - b.T @ b)
            done = n
        prior = diag_t.double() / lam
        if n == 0:
            out.append(prior.clone())
            continue
        w = torch.linalg.solve_triangular(chol[:n, :n], cross_t.double()[:, :n].T, upper=False)  # (n, m_t)
        out.append((prior - (w * w).sum(dim=0) / (lam * lam)).clamp_min(0.0))
    return out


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


def top_overlap(a: torch.Tensor, b: torch.Tensor, m: int) -> float:
    """Share of the ``m`` best entries of ``b`` that are among the ``m`` best of ``a``."""
    top_a = set(torch.topk(a, m).indices.tolist())
    top_b = set(torch.topk(b, m).indices.tolist())
    return len(top_a & top_b) / float(m)


def gumbel_top_m_inclusion(z_scores: torch.Tensor, beta: float, m: int, draws: int, generator: torch.Generator) -> torch.Tensor:
    r"""Probability that each of ``n`` candidates is among the ``m`` largest of $\beta z_i + g_i$, $g_i$ Gumbel, shape ``(n,)``."""
    n = z_scores.numel()
    u = torch.rand((draws, n), generator=generator, dtype=torch.float64).clamp_(1e-12, 1.0 - 1e-12)
    perturbed = float(beta) * z_scores.double()[None, :] - torch.log(-torch.log(u))  # (draws, n)
    top = torch.topk(perturbed, int(m), dim=1).indices  # (draws, m)
    return torch.zeros(n, dtype=torch.float64).index_add_(0, top.reshape(-1), torch.ones(top.numel(), dtype=torch.float64)) / draws


def analyze_run(log: dict[str, Any], preseed_z: torch.Tensor, preseed_jitter: torch.Tensor, seed: int, feature_counts: Sequence[int]) -> dict[str, Any]:
    """Replay one logged run under the exact kernel and each feature count."""
    z = log["embeddings"].double()  # (G, N, d)
    jv = torch.nan_to_num(log["jitter_var"].double(), nan=1.0, posinf=1.0, neginf=1.0).clamp_min(0.0)  # (G, N)
    selected, is_clone = log["selected"].bool(), log["is_clone"].bool()
    num_gens, pop, d = z.shape
    winners = [selected[g].nonzero(as_tuple=True)[0] for g in range(num_gens)]
    z_c = torch.cat([preseed_z.double()] + [z[g, winners[g]] for g in range(num_gens)], dim=0)  # (Nc, d)
    j_c = torch.cat([preseed_jitter.double().clamp_min(0.0)] + [jv[g, winners[g]] for g in range(num_gens)], dim=0)
    noise_c = SIGMA0_SQ + ALPHA_JIT * j_c
    prefix = [int(preseed_z.shape[0]) + sum(int(w.numel()) for w in winners[:g]) for g in range(num_gens)]
    alea = SIGMA0_SQ + ALPHA_JIT * jv  # (G, N)

    def _replay(kernel: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], diag_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        k_cc = kernel(z_c, z_c)
        cross = [kernel(z[g], z_c) for g in range(num_gens)]
        diag = [diag_fn(z[g]) for g in range(num_gens)]
        prior = torch.stack(diag) / PRIOR_PRECISION  # (G, N)
        epi = torch.stack(replay_epistemic(k_cc, cross, diag, noise_c, prefix))  # (G, N)
        return epi, prior

    epi_gp, prior_gp = _replay(lambda x, y: multiscale_rbf_kernel(x, y, LENGTHSCALES), lambda x: torch.ones(x.shape[0], dtype=torch.float64))
    score_gp = 0.5 * torch.log1p(epi_gp / alea)
    keep = ~is_clone
    gens = list(range(1, num_gens))
    out: dict[str, Any] = {"prefix_last": prefix[-1], "exact": {}, "features": {}}

    retained_gp = [float((epi_gp[g, keep[g]] / prior_gp[g, keep[g]]).mean()) for g in gens]
    mc = torch.Generator().manual_seed(int(seed) + 12345)

    def _curves(epi: torch.Tensor, prior: torch.Tensor, score: torch.Tensor, against: torch.Tensor | None) -> dict[str, list[float]]:
        curves: dict[str, list[float]] = {"retained": [], "score_sd": [], "spearman": [], "top12": [], "retained_ratio": [],
                                          "clone_z": [], "clone_winners": []}
        for i, g in enumerate(gens):
            m = keep[g]
            curves["retained"].append(float((epi[g, m] / prior[g, m]).mean()))
            curves["score_sd"].append(float(score[g, m].std(unbiased=False)))
            if against is not None:
                curves["spearman"].append(spearman(score[g, m], against[g, m]))
                curves["top12"].append(top_overlap(score[g, m], against[g, m], 12))
                curves["retained_ratio"].append(curves["retained"][-1] / retained_gp[i])
            # the runner standardizes over all candidates of the generation, clones included
            zs = (score[g] - score[g].mean()) / (score[g].std(unbiased=False) + 1e-8)
            if bool(is_clone[g].any()):
                curves["clone_z"].append(float(zs[is_clone[g]].mean()))
                curves["clone_winners"].append(float(gumbel_top_m_inclusion(zs, 2.0, 12, 256, mc)[is_clone[g]].sum()))
            else:
                curves["clone_z"].append(math.nan)
                curves["clone_winners"].append(0.0)
        return curves

    def _windows(curves: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        res: dict[str, dict[str, float]] = {}
        for name, lo, hi in WINDOWS:
            idx = [i for i, g in enumerate(gens) if lo <= g <= hi]
            res[name] = {k: float(np.nanmean([v[i] for i in idx])) for k, v in curves.items() if v}
        res["all"] = {k: float(np.nanmean(v)) for k, v in curves.items() if v}
        res["all"]["clone_winners_per_run"] = float(np.sum(curves["clone_winners"]))
        return res

    c_gp = _curves(epi_gp, prior_gp, score_gp, None)
    out["exact"] = {"windows": _windows(c_gp), "curves": c_gp}
    for p in feature_counts:
        rff = RffBlrObserver(embed_dim=d, num_features=int(p), lengthscales=LENGTHSCALES, seed=int(seed), device="cpu")
        feats_c = rff.features(z_c.float())  # (Nc, p)
        # every kernel call in _replay has the conditioning set as its second argument
        epi_p, prior_p = _replay(lambda x, y: rff.features(x.float()) @ feats_c.T, lambda x: (rff.features(x.float()) ** 2).sum(dim=1))
        score_p = 0.5 * torch.log1p(epi_p / alea)
        c_p = _curves(epi_p, prior_p, score_p, score_gp)
        block: dict[str, Any] = {"windows": _windows(c_p), "curves": c_p}
        predicted = [max(0.0, 1.0 - prefix[g] / float(p)) for g in gens]
        block["predicted_retained_curve"] = predicted
        block["retained_minus_predicted_mean_abs"] = float(np.mean([abs(a - b) for a, b in zip(c_p["retained"], predicted)]))
        block["retained_ratio_minus_predicted_mean_abs"] = float(np.mean([abs(a - b) for a, b in zip(c_p["retained_ratio"], predicted)]))
        if int(p) == 1024 and "epistemic" in log:
            logged = log["epistemic"].double()
            diff = (epi_p - logged).abs()
            block["reproduction_max_abs_diff_vs_logged"] = float(diff.max())
            block["reproduction_max_rel_diff_vs_logged"] = float((diff / logged.abs().clamp_min(1e-6)).max())
        out["features"][str(p)] = block
        del feats_c
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--log-dir", type=str, default="outputs/paper1/lineage_logging_10seed")
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/rff_saturation")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--feature-counts", type=int, nargs="+", default=list(FEATURE_COUNTS))
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))
    resolve = lambda p: Path(p) if Path(p).is_absolute() else REPO_ROOT / p
    log_dir, output_dir = resolve(args.log_dir), resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from efe_picbreeder.encoder import DINOv2Encoder
    from efe_picbreeder.engine.runner import make_trivial_stimuli

    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=torch.device("cpu"), cpu_bf16=True)
    per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        path = log_dir / "runs" / f"rff_blr_logged_seed{seed}" / "lineage_log.pt"
        if not path.exists():
            print(f"missing {path}")
            continue
        log = torch.load(path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            pre = encoder.encode_with_jitter(make_trivial_stimuli(render_size=112, device="cpu", seed=int(seed)), num_views=2, max_shift_px=1.0)
        if int(pre.embeddings.shape[0]) != NUM_PRESEED:
            raise SystemExit(f"expected {NUM_PRESEED} pre-seed stimuli, got {int(pre.embeddings.shape[0])}")
        res = analyze_run(log, pre.embeddings.float().cpu(), pre.jitter_var.float().cpu(), int(seed), args.feature_counts)
        per_seed[str(seed)] = res
        rep = res["features"].get("1024", {})
        print(
            f"seed {seed}: p=1024 reproduction max |diff| {rep.get('reproduction_max_abs_diff_vs_logged', float('nan')):.2e}; "
            + "; ".join(f"p={p} spearman late {res['features'][str(p)]['windows']['gen_85_199']['spearman']:.3f}" for p in args.feature_counts),
            flush=True,
        )

    def _agg(getter: Callable[[dict[str, Any]], float]) -> dict[str, float]:
        v = [float(getter(r)) for r in per_seed.values()]
        return {"mean": float(np.mean(v)), "sd": sample_sd(v) if len(v) > 1 else math.nan, "min": float(np.min(v)), "max": float(np.max(v))}

    summary: dict[str, Any] = {"exact": {}, "features": {}}
    window_names = [w[0] for w in WINDOWS] + ["all"]
    for w in window_names:
        summary["exact"][w] = {k: _agg(lambda r, k=k, w=w: r["exact"]["windows"][w][k]) for k in ("retained", "score_sd", "clone_z", "clone_winners")}
    summary["exact"]["all"]["clone_winners_per_run"] = _agg(lambda r: r["exact"]["windows"]["all"]["clone_winners_per_run"])
    for p in args.feature_counts:
        block: dict[str, Any] = {}
        for w in window_names:
            block[w] = {k: _agg(lambda r, k=k, w=w, p=p: r["features"][str(p)]["windows"][w][k])
                        for k in ("retained", "score_sd", "spearman", "top12", "retained_ratio", "clone_z", "clone_winners")}
        block["all"]["clone_winners_per_run"] = _agg(lambda r, p=p: r["features"][str(p)]["windows"]["all"]["clone_winners_per_run"])
        block["retained_minus_predicted_mean_abs"] = _agg(lambda r, p=p: r["features"][str(p)]["retained_minus_predicted_mean_abs"])
        block["retained_ratio_minus_predicted_mean_abs"] = _agg(lambda r, p=p: r["features"][str(p)]["retained_ratio_minus_predicted_mean_abs"])
        if int(p) == 1024:
            block["reproduction_max_abs_diff_vs_logged"] = _agg(lambda r: r["features"]["1024"].get("reproduction_max_abs_diff_vs_logged", math.nan))
            block["reproduction_max_rel_diff_vs_logged"] = _agg(lambda r: r["features"]["1024"].get("reproduction_max_rel_diff_vs_logged", math.nan))
        summary["features"][str(p)] = block
    # seed-mean curves, for a figure or a table by generation
    gens = list(range(1, 200))
    mean_curves: dict[str, Any] = {"generation": gens, "exact_retained": np.mean([r["exact"]["curves"]["retained"] for r in per_seed.values()], axis=0).tolist()}
    for p in args.feature_counts:
        for k in ("retained", "spearman", "top12", "score_sd", "retained_ratio", "clone_z"):
            mean_curves[f"p{p}_{k}"] = np.mean([r["features"][str(p)]["curves"][k] for r in per_seed.values()], axis=0).tolist()

    out_path = output_dir / "analysis.json"
    out_path.write_text(json.dumps({"seeds": list(per_seed), "summary": summary, "mean_curves": mean_curves, "per_seed": per_seed}, indent=1), encoding="utf-8")
    write_provenance(out_path, build_provenance({"feature_counts": list(args.feature_counts), "lengthscales": LENGTHSCALES,
                                                 "prior_precision": PRIOR_PRECISION, "sigma0_sq": SIGMA0_SQ, "alpha_jit": ALPHA_JIT}, repo_root=REPO_ROOT))

    fmt = lambda b: f"{b['mean']:.3f} +/- {b['sd']:.3f}"
    print("\nExact kernel: retained variance and score spread by window")
    for w in window_names:
        print(f"  {w}: retained {fmt(summary['exact'][w]['retained'])}, score sd {fmt(summary['exact'][w]['score_sd'])}, "
              f"clone z {fmt(summary['exact'][w]['clone_z'])}")
    print(f"  expected clone winners per run: {fmt(summary['exact']['all']['clone_winners_per_run'])}")
    for p in args.feature_counts:
        b = summary["features"][str(p)]
        print(f"\np = {p}: mean |retained - max(0, 1 - N/p)| {fmt(b['retained_minus_predicted_mean_abs'])}")
        if "reproduction_max_abs_diff_vs_logged" in b:
            print(f"  reproduction of the logged epistemic variance: max abs diff {b['reproduction_max_abs_diff_vs_logged']['max']:.3e}, "
                  f"max rel diff {b['reproduction_max_rel_diff_vs_logged']['max']:.3e}")
        for w in window_names:
            print(f"  {w}: retained {fmt(b[w]['retained'])}, ratio to exact {fmt(b[w]['retained_ratio'])}, spearman {fmt(b[w]['spearman'])}, "
                  f"top-12 overlap {fmt(b[w]['top12'])}, score sd {fmt(b[w]['score_sd'])}, clone z {fmt(b[w]['clone_z'])}")
        print(f"  mean |ratio to exact - max(0, 1 - N/p)| {fmt(b['retained_ratio_minus_predicted_mean_abs'])}; "
              f"expected clone winners per run {fmt(b['all']['clone_winners_per_run'])}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

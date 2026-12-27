r"""Analysis of the hypothesis 8 runs (``scripts/run_shift_penalty_control.py``).

The runs form a factorial of RFF-BLR with elitism clones barred: the shift penalty on or off, and
the renderer taking one point sample per pixel or the average of a $4\times$ finer grid
(:class:`efe_picbreeder.cppn.supersample.SupersampledRenderer`). A fifth arm computes the penalty
from a whole-pixel translation. Arms evolved under different renderers store their winners in
different image spaces, so every archive is brought to both: each run keeps its winners' genomes,
and the archive is re-rendered and re-encoded under the renderer the run did not use.

Per run the script reports

``spacing_point``, ``spacing_aa``   ``koleo_raw`` of the archive (the mean log nearest-neighbor distance of
                                    ``scripts/analyze_knn_clone_control.py``) with every winner rendered
                                    point-sampled, and with every winner rendered anti-aliased.
``sens_point``, ``sens_aa``         mean over the final population of the shift variance
                                    $\tfrac14\lVert z(o) - z(T_{1/2,1/2}o)\rVert^2$ of the point-sampled
                                    render $o$, and of the anti-aliased render $\bar o$.
``alias_energy``                    mean over the final population of
                                    $\overline{(o-\bar o)^2}/\mathrm{Var}(o)$.
``alias_dist``                      mean over the final population of $\tfrac14\lVert z(o) - z(\bar o)\rVert^2$.

together with the remaining archive measures in both renderings, final-population effective ranks
under DINOv2-S/14 and CLIP ViT-B/32 in both renderings, the perplexity of the selection distribution,
and, for the anti-aliased arms, the distance of the $4\times$ render from an $8\times$ render as a
check on the manipulation. The registered family is read from ``registered_family.json`` in the run
folder, which was written before the ten-seed runs.

Follow-up tests are read from every ``registered_followup*.json`` in the run folder and corrected by
Holm's method over all of them together. Arms that repeat a stored clone-control regime are compared
with its archive entry for entry.
"""

from __future__ import annotations

import argparse
import gzip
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


_NUM_THREADS = _early_threads(sys.argv[1:])
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(_NUM_THREADS)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_knn_clone_control as clone  # noqa: E402
import measure_shift_penalty_variants as var  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config  # noqa: E402
from efe_picbreeder.cppn import Genome  # noqa: E402
from efe_picbreeder.cppn.renderer import CPPNRenderer  # noqa: E402
from efe_picbreeder.cppn.supersample import SupersampledRenderer  # noqa: E402
from efe_picbreeder.diagnostics import effective_rank  # noqa: E402
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint  # noqa: E402
from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder  # noqa: E402
from efe_picbreeder.provenance import build_provenance, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_comparison, sample_sd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
CELL_ARMS: dict[str, str] = {
    "P_S": "rff_blr_reference",
    "0_S": "rff_blr_no_penalty",
    "P_A": "rff_blr_aa4",
    "0_A": "rff_blr_no_penalty_aa4",
    "I_S": "rff_blr_integer_shift",
}
EXTRA_ARMS: list[str] = ["knn_k15_reference", "knn_k15_jitter_reference", "rff_blr_divisor_only", "rff_blr_update_only", "knn_k15_aa4"]
# Arms that repeat a stored clone-control regime and must reproduce its archive.
REPRODUCES: dict[str, str] = {
    "rff_blr_reference": "rff_blr_clones_barred",
    "knn_k15_reference": "knn_k15_clones_barred",
    "knn_k15_jitter_reference": "knn_k15_jitter_clones_barred",
}
HIGHER_IS_BETTER: dict[str, bool] = {
    "spacing_point": True,
    "spacing_aa": True,
    "median_nn_point": True,
    "median_nn_aa": True,
    "erank_point": True,
    "erank_aa": True,
    "late_revisits_point": False,
    "late_revisits_aa": False,
    "sens_point": False,
    "sens_aa": False,
    "alias_energy": False,
    "alias_dist": False,
    "final_dinov2_erank_point": True,
    "final_dinov2_erank_aa": True,
    "final_clip_erank_point": True,
    "final_clip_erank_aa": True,
    "n_eff_late": True,
    "mean_nodes": True,
}
DESCRIPTIVE_PAIRS: list[tuple[str, str]] = [("0_S", "P_S"), ("0_A", "P_A"), ("0_A", "0_S"), ("P_A", "P_S"), ("I_S", "P_S"), ("I_S", "0_S")]
KNN_REFERENCE_ARM = "knn_k15_clones_barred"


def load_winner_genomes(run_dir: Path) -> tuple[list[Genome], list[int]]:
    """Winner genomes of a run in archive order, with their generations."""
    with gzip.open(run_dir / "winner_genomes.json.gz", "rt", encoding="utf-8") as fh:
        records = json.load(fh)
    return [Genome.from_dict(r) for r in records], [int(r["gen"]) for r in records]


@torch.no_grad()
def encode_genomes(genomes: list[Genome], renderer: Any, encoder: Any, batch: int = 48) -> torch.Tensor:
    """Render ``genomes`` with ``renderer`` and encode one unshifted view each; shape ``(N, d)`` float32."""
    rows: list[torch.Tensor] = []
    for start in range(0, len(genomes), batch):
        rows.append(encoder.encode(renderer.render_batch(genomes[start : start + batch])).detach().float().cpu())
    return torch.cat(rows, dim=0)


def archive_in_both_renderings(
    run_dir: Path, summary: dict[str, Any], renderer: CPPNRenderer, aa: SupersampledRenderer, dinov2: DINOv2Encoder
) -> tuple[torch.Tensor, torch.Tensor, list[int], float]:
    """The winner archive rendered point-sampled and anti-aliased, ``(N, d)`` each, and a round-trip check.

    The archive the run stored is the one its own renderer produced. The other is re-rendered from
    the stored genomes and cached beside the run. The last value is the largest absolute difference
    between the stored archive and a re-render of its first 96 winners under the run's own renderer.
    """
    generations = int(summary["generations"])
    stored, gens = clone._load_archive(run_dir, generations)
    stored = stored.float()
    genomes, genome_gens = load_winner_genomes(run_dir)
    if genome_gens != [int(g) for g in gens]:
        raise SystemExit(f"{run_dir.name}: stored winner genomes do not line up with the archive generations")
    evolved_aa = int(summary.get("aa_factor", 1)) > 1
    other_renderer = renderer if evolved_aa else aa
    own_renderer = aa if evolved_aa else renderer
    cache = run_dir / f"archive_rerender_{'point' if evolved_aa else f'aa{aa.factor}'}.pt"
    source = file_sha256(run_dir / "winner_genomes.json.gz")
    payload = torch.load(cache, map_location="cpu", weights_only=True) if cache.exists() else None
    # a cache written before the hash was stored is taken if it covers the same winners
    if payload is not None and payload.get("winner_genomes_sha256", source) == source and list(payload["archive_gens"]) == list(gens):
        other = payload["archive_embeddings"].float()
    else:
        other = encode_genomes(genomes, other_renderer, dinov2)
        torch.save({"archive_embeddings": other, "archive_gens": gens, "winner_genomes_sha256": source}, cache)
    roundtrip = float((encode_genomes(genomes[:96], own_renderer, dinov2) - stored[:96]).abs().max())
    point, smooth = (other, stored) if evolved_aa else (stored, other)
    return point, smooth, [int(g) for g in gens], roundtrip


@torch.no_grad()
def final_population_measures(
    run_dir: Path, summary: dict[str, Any], renderer: CPPNRenderer, aa: SupersampledRenderer, dinov2: DINOv2Encoder, clip: CLIPEncoder
) -> dict[str, float]:
    """Shift variance, aliasing and effective ranks of the final population in both renderings."""
    generations = int(summary["generations"])
    population = safe_load_checkpoint(run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt", map_location="cpu")["population"]
    m = var.measure_population(population, renderer, aa, dinov2)
    point = renderer.render_batch(population)  # (P, 3, N, N)
    smooth = aa.render_batch(population)  # (P, 3, N, N)

    def _erank(encoder: Any, images: torch.Tensor) -> float:
        return float(effective_rank(F.normalize(encoder.encode(images).float().cpu(), p=2, dim=-1, eps=1e-12)))

    out = {
        "sens_point": float(m["half"].mean()),
        "sens_aa": float(m["half_aa"].mean()),
        "alias_energy": float(m["e_alias"].mean()),
        "alias_dist": float(m["alias"].mean()),
        "shift11_point": float(m["shift11"].mean()),
        "blur_point": float(m["blur"].mean()),
        "final_dinov2_erank_point": _erank(dinov2, point),
        "final_dinov2_erank_aa": _erank(dinov2, smooth),
        "final_clip_erank_point": _erank(clip, point),
        "final_clip_erank_aa": _erank(clip, smooth),
    }
    if int(summary.get("aa_factor", 1)) > 1:
        # Manipulation check: how far the renderer the run used is from a render twice as fine.
        finer = SupersampledRenderer(renderer, factor=2 * aa.factor, chunk_size=6).render_batch(population)
        out["residual_alias_energy_vs_finer"] = float(var.relative_energy(smooth, finer).mean())
        out["residual_alias_dist_vs_finer"] = float(var.two_view_variance(dinov2.encode(smooth).cpu(), dinov2.encode(finer).cpu()).mean())
    return out


def run_logs(run_dir: Path) -> dict[str, float]:
    """Selection perplexity over generations 85 to 199 and the final mean node count, from ``metrics.jsonl``."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    late = [float(r["n_eff"]) for r in rows if int(r["gen"]) >= 85]
    return {"n_eff_late": sum(late) / len(late), "mean_nodes": float(rows[-1]["mean_nodes"]), "wall_time_s": float(rows[-1]["wall_time_s"])}


CACHE_AA_FACTOR_BEFORE_INPUTS: int = 4  # factor of the cached records that were written without their inputs


def cached_measures(record: dict[str, Any] | None, inputs: dict[str, Any]) -> dict[str, float] | None:
    """Measures of a cached record if it was made from ``inputs`` (factor and file hashes), else ``None``.

    A record without ``inputs`` predates them; it was computed at a factor of ``CACHE_AA_FACTOR_BEFORE_INPUTS``.
    """
    if record is None:
        return None
    if "inputs" not in record:
        return record if inputs["aa_factor"] == CACHE_AA_FACTOR_BEFORE_INPUTS else None
    return record["measures"] if record["inputs"] == inputs else None


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": sum(values) / len(values), "sd": sample_sd(values), "min": min(values), "max": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run-dir", type=str, default="outputs/paper1/shift_penalty_control_10seed")
    parser.add_argument("--clone-control-dir", type=str, default="outputs/paper1/knn_clone_control_10seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--aa-factor", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))

    run_root = (REPO_ROOT / args.run_dir) if not Path(args.run_dir).is_absolute() else Path(args.run_dir)
    clone_root = (REPO_ROOT / args.clone_control_dir) if not Path(args.clone_control_dir).is_absolute() else Path(args.clone_control_dir)
    family = json.loads((run_root / "registered_family.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in args.seeds]

    dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)
    clip = CLIPEncoder(model_name="openai/clip-vit-base-patch32", device="cpu", cpu_bf16=True)

    per_run: dict[str, dict[int, dict[str, float]]] = {}
    missing: list[str] = []
    per_run_cache = run_root / "analysis_per_run_cache.json"
    cached: dict[str, dict[str, dict[str, Any]]] = json.loads(per_run_cache.read_text(encoding="utf-8")) if per_run_cache.exists() else {}
    for arm in list(CELL_ARMS.values()) + EXTRA_ARMS:
        for seed in seeds:
            run_dir = run_root / "runs" / f"{arm}_seed{seed}"
            if not (run_dir / "run_summary.json").exists() or not (run_dir / "winner_genomes.json.gz").exists():
                if arm in CELL_ARMS.values():
                    missing.append(f"{arm}_seed{seed}")
                continue
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            inputs = {
                "aa_factor": int(args.aa_factor),
                "checkpoint_sha256": file_sha256(run_dir / "checkpoints" / f"gen_{int(summary['generations']) - 1:04d}.pt"),
                "winner_genomes_sha256": file_sha256(run_dir / "winner_genomes.json.gz"),
            }
            known = cached_measures(cached.get(arm, {}).get(str(seed)), inputs)
            if known is not None:
                per_run.setdefault(arm, {})[seed] = known
                continue
            cfg = load_config(REPO_ROOT / summary["base_config"])
            cfg.cppn.render_size = int(summary["config"]["cppn"]["render_size"])
            renderer = CPPNRenderer(cfg.cppn, device=torch.device("cpu"))
            aa = SupersampledRenderer(renderer, factor=int(args.aa_factor), chunk_size=12)
            point, smooth, gens, roundtrip = archive_in_both_renderings(run_dir, summary, renderer, aa, dinov2)
            m: dict[str, float] = {"archive_roundtrip_max_abs_diff": roundtrip}
            for label, emb in (("point", point), ("aa", smooth)):
                am = clone.archive_metrics(emb, gens)
                m[f"spacing_{label}"] = am["koleo_raw"]
                m[f"median_nn_{label}"] = am["median_nn"]
                m[f"erank_{label}"] = am["effective_rank"]
                m[f"late_revisits_{label}"] = am["late_revisits"]
                m[f"repeat_winners_{label}"] = am["repeat_winners"]
                m[f"copies_{label}"] = am["copies"]
            m.update(final_population_measures(run_dir, summary, renderer, aa, dinov2, clip))
            m.update(run_logs(run_dir))
            m["clone_winners"] = float(summary["clone_winners_total"])
            per_run.setdefault(arm, {})[seed] = m
            cached.setdefault(arm, {})[str(seed)] = {"inputs": inputs, "measures": m}
            per_run_cache.write_text(json.dumps(cached, indent=1), encoding="utf-8")
            print(
                f"{arm} seed={seed}: spacing point {m['spacing_point']:.4f} aa {m['spacing_aa']:.4f} | sens point {m['sens_point']:.5f} "
                f"aa {m['sens_aa']:.5f} | alias energy {m['alias_energy']:.4f} | round trip {roundtrip:.1e}",
                flush=True,
            )

    complete = [arm for arm, runs in per_run.items() if all(s in runs for s in seeds)]
    aggregates = {
        arm: {k: mean_sd([per_run[arm][s][k] for s in seeds]) for k in per_run[arm][seeds[0]] if all(k in per_run[arm][s] for s in seeds)}
        for arm in complete
    }
    totals = {arm: {k: int(sum(per_run[arm][s][k] for s in seeds)) for k in ("late_revisits_point", "late_revisits_aa")} for arm in complete}

    def compare(arm_a: str, arm_b: str, metric: str) -> dict[str, Any] | None:
        if arm_a not in complete or arm_b not in complete:
            return None
        xa = [per_run[arm_a][s][metric] for s in seeds]
        xb = [per_run[arm_b][s][metric] for s in seeds]
        out = paired_comparison(xa, xb, higher_is_better=HIGHER_IS_BETTER[metric])
        if metric.startswith("spacing"):
            out["distance_ratio_exp_mean_diff"] = float(math.exp(out["mean_diff"]))
        return out

    registered: dict[str, Any] = {}
    for test in family["tests"]:
        res = compare(CELL_ARMS[test["a"]], CELL_ARMS[test["b"]], test["outcome"])
        if res is not None:
            registered[test["id"]] = {"a": test["a"], "b": test["b"], "outcome": test["outcome"], **res}
    if len(registered) == len(family["tests"]):
        adjusted = holm_adjust({k: float(v["p_two_sided"]) for k, v in registered.items()})
        for k, p in adjusted.items():
            registered[k]["p_holm"] = p

    descriptive: dict[str, Any] = {}
    for a, b in DESCRIPTIVE_PAIRS:
        for metric in HIGHER_IS_BETTER:
            res = compare(CELL_ARMS[a], CELL_ARMS[b], metric)
            if res is not None:
                descriptive[f"{a} - {b} | {metric}"] = res
    for metric in HIGHER_IS_BETTER:
        res = compare("knn_k15_jitter_reference", "knn_k15_reference", metric)
        if res is not None:
            descriptive[f"knn_k15_jitter_reference - knn_k15_reference | {metric}"] = res
    for extra in EXTRA_ARMS:
        for metric in HIGHER_IS_BETTER:
            for ref in ("P_S", "0_S", "P_A", "0_A"):
                res = compare(extra, CELL_ARMS[ref], metric)
                if res is not None:
                    descriptive[f"{extra} - {ref} | {metric}"] = res

    # Interaction of penalty and rendering: (0_S - P_S) - (0_A - P_A), paired by seed.
    # Follow-up tests, each file fixed after the results before it were read and before its own runs.
    followup: dict[str, Any] = {}
    followup_files = sorted(run_root.glob("registered_followup*.json"))
    followup_def: dict[str, Any] = {
        "files": {f.name: json.loads(f.read_text(encoding="utf-8")) for f in followup_files},
        "tests": [t for f in followup_files for t in json.loads(f.read_text(encoding="utf-8"))["tests"]],
        "correction": "Holm over the tests of all follow-up files together",
    }
    for test in followup_def["tests"]:
        res = compare(CELL_ARMS.get(test["a"], test["a"]), CELL_ARMS.get(test["b"], test["b"]), test["outcome"])
        if res is not None:
            followup[test["id"]] = {"a": test["a"], "b": test["b"], "outcome": test["outcome"], **res}
    if followup and len(followup) == len(followup_def["tests"]):
        for k, p_adj in holm_adjust({k: float(v["p_two_sided"]) for k, v in followup.items()}).items():
            followup[k]["p_holm"] = p_adj

    # Arms that repeat a stored regime: is the archive the stored one, entry for entry?
    reproduction: dict[str, Any] = {}
    for arm, stored_arm in REPRODUCES.items():
        if arm not in complete:
            continue
        equal = 0
        worst = 0.0
        for s in seeds:
            ours, our_gens = clone._load_archive(run_root / "runs" / f"{arm}_seed{s}", 200)
            theirs_dir = clone_root / "runs" / f"{stored_arm}_seed{s}"
            if not theirs_dir.exists():
                continue
            theirs, their_gens = clone._load_archive(theirs_dir, 200)
            same = ours.shape == theirs.shape and list(our_gens) == list(their_gens) and bool(torch.equal(ours, theirs))
            equal += int(same)
            if not same and ours.shape == theirs.shape:
                worst = max(worst, float((ours.float() - theirs.float()).abs().max()))
        reproduction[arm] = {"stored_arm": stored_arm, "seeds_bitwise_equal": equal, "n": len(seeds), "max_abs_diff_where_unequal": worst}

    interactions: dict[str, Any] = {}
    if all(CELL_ARMS[c] in complete for c in ("P_S", "0_S", "P_A", "0_A")):
        for metric in ("sens_aa", "sens_point", "spacing_aa", "spacing_point", "alias_energy", "erank_aa", "final_clip_erank_aa"):
            std = [per_run[CELL_ARMS["0_S"]][s][metric] - per_run[CELL_ARMS["P_S"]][s][metric] for s in seeds]
            ant = [per_run[CELL_ARMS["0_A"]][s][metric] - per_run[CELL_ARMS["P_A"]][s][metric] for s in seeds]
            interactions[metric] = paired_comparison(std, ant, higher_is_better=True)

    # The no-penalty selector against stored clone-barred nearest-neighbor novelty, in the space both ran in.
    knn_reference: dict[str, Any] = {}
    clone_analysis = clone_root / "analysis.json"
    if clone_analysis.exists() and CELL_ARMS["0_S"] in complete:
        stored = json.loads(clone_analysis.read_text(encoding="utf-8"))["per_run"].get(KNN_REFERENCE_ARM, {})
        if all(str(s) in stored for s in seeds):
            mapping = {
                "spacing_point": ("koleo_raw", True),
                "median_nn_point": ("median_nn", True),
                "erank_point": ("effective_rank", True),
                "late_revisits_point": ("late_revisits", False),
                "final_clip_erank_point": ("final_pop_clip_erank", True),
                "final_dinov2_erank_point": ("final_pop_dinov2_erank", True),
                "sens_point": ("final_pop_shift_sens", False),
            }
            for arm_key in ("0_S", "P_S"):
                for ours, (theirs, higher) in mapping.items():
                    xa = [per_run[CELL_ARMS[arm_key]][s][ours] for s in seeds]
                    xb = [float(stored[str(s)][theirs]) for s in seeds]
                    res = paired_comparison(xa, xb, higher_is_better=higher)
                    if ours.startswith("spacing"):
                        res["distance_ratio_exp_mean_diff"] = float(math.exp(res["mean_diff"]))
                    knn_reference[f"{arm_key} - {KNN_REFERENCE_ARM} | {ours}"] = res

    out = {
        "seeds": seeds,
        "aa_factor": int(args.aa_factor),
        "cells": CELL_ARMS,
        "complete_arms": complete,
        "missing_runs": missing,
        "aggregates": aggregates,
        "late_revisit_totals": totals,
        "registered_family": registered,
        "registered_family_definition": family,
        "followup_family": followup,
        "followup_family_definition": followup_def,
        "reproduction_of_stored_archives": reproduction,
        "descriptive_comparisons": descriptive,
        "interactions_standard_minus_antialiased": interactions,
        "no_penalty_against_stored_knn": knn_reference,
        "per_run": {arm: {str(s): m for s, m in runs.items()} for arm, runs in per_run.items()},
    }
    out_path = run_root / "analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_provenance(out_path, build_provenance({"seeds": seeds, "aa_factor": int(args.aa_factor), "cells": CELL_ARMS}, repo_root=REPO_ROOT))

    cols = ["spacing_point", "spacing_aa", "median_nn_aa", "erank_point", "erank_aa", "sens_point", "sens_aa", "alias_energy", "alias_dist",
            "final_clip_erank_point", "final_clip_erank_aa", "final_dinov2_erank_aa", "n_eff_late", "mean_nodes"]
    print(f"\ncomplete arms: {complete}; missing runs: {len(missing)}")
    print("\n| arm | " + " | ".join(cols) + " | late revisits point / aa |")
    print("|" + " --- |" * (len(cols) + 2))
    for arm in complete:
        agg = aggregates[arm]
        cells = " | ".join(f"{agg[c]['mean']:.4f} +/- {agg[c]['sd']:.4f}" for c in cols)
        print(f"| {arm} | {cells} | {totals[arm]['late_revisits_point']} / {totals[arm]['late_revisits_aa']} |")
    for arm in complete:
        agg = aggregates[arm]
        extra = ""
        if "residual_alias_energy_vs_finer" in agg:
            extra = (f"; residual aliasing against a render twice as fine: energy {agg['residual_alias_energy_vs_finer']['mean']:.5f}, "
                     f"distance {agg['residual_alias_dist_vs_finer']['mean']:.5f}")
        print(f"  {arm}: archive round trip max abs diff {agg['archive_roundtrip_max_abs_diff']['max']:.2e}, clone winners {agg['clone_winners']['mean']:.1f}{extra}")

    def _line(key: str, r: dict[str, Any]) -> str:
        ratio = f", ratio {r['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in r else ""
        holm = f", Holm p={r['p_holm']:.4f}" if "p_holm" in r else ""
        return (f"  {key}: {r['mean_a']:.5f} vs {r['mean_b']:.5f}, diff {r['mean_diff']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]{ratio}, "
                f"a better {r['a_wins']}/{r['n']}, p={r['p_two_sided']:.4f}{holm}")

    print("\nRegistered family (Holm over nine):")
    for key, r in registered.items():
        print(_line(f"{key} {r['a']} - {r['b']} | {r['outcome']}", r))
    if followup:
        print("\nFollow-up tests (Holm over all of them):")
        for key, r in followup.items():
            print(_line(f"{key} {r['a']} - {r['b']} | {r['outcome']}", r))
    for arm, r in reproduction.items():
        print(f"  {arm} against stored {r['stored_arm']}: archives bitwise equal on {r['seeds_bitwise_equal']} of {r['n']} seeds"
              + (f", max abs diff {r['max_abs_diff_where_unequal']:.2e} where unequal" if r["seeds_bitwise_equal"] < r["n"] else ""))
    print("\nInteraction, (0_S - P_S) - (0_A - P_A):")
    for key, r in interactions.items():
        print(_line(key, r))
    print("\nNo-penalty and reference arms against stored clone-barred nearest-neighbor novelty:")
    for key, r in knn_reference.items():
        print(_line(key, r))
    print("\nDescriptive comparisons (unadjusted):")
    for key, r in descriptive.items():
        print(_line(key, r))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

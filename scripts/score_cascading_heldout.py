r"""Score stored cascading-exaptation archives with the held-out detail critic (Paper 1, control 4a).

The cascading headline ``u_detail_eot`` is scored by the CLIP checkpoint, prompts and views that the
refinement bursts optimize. This script rescores the archives a completed run already stored, with a
critic that differs in all three (:mod:`efe_picbreeder.diagnostics.heldout_critic`), so no evolution
is repeated. For each seed and arm it loads the final checkpoint, takes every niche's top elite, and
computes the held-out concept margin

.. math::
    m = \frac{1}{V} \sum_{v=1}^{V} \Big( \frac{1}{P} \sum_p \langle z_v, t^+_p \rangle
        - \max_n \langle z_v, t^-_n \rangle \Big).

The run's own rankings (``top8_by_detail``, ``top16_by_detail``) are reused, so selection on
``u_detail_eot`` and scoring on the held-out critic are separated. Arms are compared on matched seeds
with the exact sign-flip test and a paired-t 95% interval; the two primary comparisons are Holm
adjusted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer  # noqa: E402
from efe_picbreeder.diagnostics.heldout_critic import HeldOutDetailCritic, evaluate_archive_heldout  # noqa: E402
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint  # noqa: E402
from efe_picbreeder.engine.branching_archive import NicheEntry  # noqa: E402
from efe_picbreeder.provenance import build_provenance, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_comparison  # noqa: E402

BURST_CRITIC_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_HELDOUT_MODEL = "openai/clip-vit-base-patch16"
ARMS: tuple[str, ...] = ("cascading_efe", "flat_branching", "flat_matched_injection")
TREATMENT = "cascading_efe"
PRIMARY_METRIC = "top8_by_detail_mean_heldout_margin"


class StoredArchive:
    """Minimal archive view: ``niches[concept]`` is a list of ``NicheEntry``, best first."""

    def __init__(self, niches: Mapping[str, list[NicheEntry]]) -> None:
        self.niches = dict(niches)


def archive_from_checkpoint(ckpt: Mapping[str, Any]) -> StoredArchive:
    """Rebuild the niche archive stored in a cascading or branching checkpoint."""
    raw = (ckpt.get("archive") or {}).get("niches") or {}
    return StoredArchive({c: [NicheEntry.from_dict(e) for e in bucket] for c, bucket in raw.items() if bucket})


def final_checkpoint(arm_dir: Path) -> Path:
    """The last ``gen_*.pt`` checkpoint of an arm (the archive the run evaluated)."""
    ckpts = sorted((arm_dir / "checkpoints").glob("gen_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints under {arm_dir}")
    return ckpts[-1]


def stored_rankings(seed_summary: Mapping[str, Any], arm: str) -> dict[str, list[dict[str, Any]]]:
    """The run's own ``u_detail_eot`` rankings for ``arm`` (top-16 is not stored for the injection arm)."""
    if arm == "flat_matched_injection":
        rows = seed_summary["stage2_controls"]["flat_matched_injection"]["uniform_eval_top8_by_detail"]
        return {"top8_by_detail": list(rows)}
    ev = seed_summary["uniform_eval"][arm]
    return {"top8_by_detail": list(ev["top8_by_detail"]), "top16_by_detail": list(ev["top16_by_detail"])}


def ranking_identity(archive: StoredArchive, rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count ranked rows whose genome is the niche's top elite in the reloaded archive."""
    matched = sum(
        1
        for r in rows
        if archive.niches.get(str(r["concept_label"]))
        and int(archive.niches[str(r["concept_label"])][0].genome.genome_id) == int(r["genome_id"])
    )
    return {"rows": len(rows), "top_elite_genome_matches": int(matched)}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=str, default="outputs/paper1/phase12_cascading_10seed")
    p.add_argument("--output-dir", type=str, default="outputs/paper1/phase12_cascading_10seed_heldout")
    p.add_argument("--heldout-critic-model", type=str, default=DEFAULT_HELDOUT_MODEL)
    p.add_argument("--heldout-critic-views", type=int, default=4)
    p.add_argument("--heldout-critic-view-seed", type=int, default=8819)
    p.add_argument("--render-size", type=int, default=112)
    p.add_argument("--num-threads", type=int, default=4)
    args = p.parse_args(argv)
    if args.heldout_critic_model == BURST_CRITIC_MODEL:
        raise SystemExit(f"--heldout-critic-model must differ from the burst critic {BURST_CRITIC_MODEL!r}")

    torch.set_num_threads(int(args.num_threads))
    t0 = time.perf_counter()
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else REPO_ROOT / args.run_dir
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    critic = HeldOutDetailCritic.from_clip(
        args.heldout_critic_model,
        device="cpu",
        num_views=int(args.heldout_critic_views),
        view_seed=int(args.heldout_critic_view_seed),
    )
    renderer = CPPNRenderer(CPPNConfig(render_size=int(args.render_size), color_mode="hsv"), device="cpu")

    seed_dirs = sorted((d for d in run_dir.glob("seed_*") if d.is_dir()), key=lambda d: int(d.name.split("_")[1]))
    per_seed: dict[str, dict[str, Any]] = {}
    for sd in seed_dirs:
        seed = sd.name.split("_")[1]
        summ = json.loads((sd / "seed_summary.json").read_text(encoding="utf-8"))
        per_seed[seed] = {}
        for arm in ARMS:
            arm_dir = sd / arm
            if not arm_dir.exists():
                continue
            ck = final_checkpoint(arm_dir)
            archive = archive_from_checkpoint(safe_load_checkpoint(ck))
            ranks = stored_rankings(summ, arm)
            res = evaluate_archive_heldout(
                archive, renderer, critic, treatment_ranking=ranks, render_size=int(args.render_size)
            )
            res["checkpoint"] = ck.name
            res["ranking_identity"] = {k: ranking_identity(archive, v) for k, v in ranks.items()}
            per_seed[seed][arm] = res
            print(
                f"[heldout] seed={seed} {arm}: niches={res['num_niches']} "
                f"top8_by_detail={res['top8_by_detail_mean_heldout_margin']:+.4f}",
                flush=True,
            )

    seeds = [s for s in per_seed if all(a in per_seed[s] for a in ARMS)]
    metrics = (
        "top8_by_detail_mean_heldout_margin",
        "top8_by_heldout_mean_heldout_margin",
        "top16_by_heldout_mean_heldout_margin",
        "archive_mean_heldout_margin",
        "num_niches_heldout_positive",
    )
    comparisons: dict[str, dict[str, Any]] = {}
    for other in ("flat_branching", "flat_matched_injection"):
        for m in metrics:
            a = [float(per_seed[s][TREATMENT][m]) for s in seeds]
            b = [float(per_seed[s][other][m]) for s in seeds]
            comparisons[f"{TREATMENT}_vs_{other}.{m}"] = paired_comparison(a, b)
        a16 = [float(per_seed[s][TREATMENT]["top16_by_detail_mean_heldout_margin"]) for s in seeds]
        if other == "flat_branching":
            b16 = [float(per_seed[s][other]["top16_by_detail_mean_heldout_margin"]) for s in seeds]
            comparisons[f"{TREATMENT}_vs_{other}.top16_by_detail_mean_heldout_margin"] = paired_comparison(a16, b16)
    primary = {
        k: float(v["p_two_sided"]) for k, v in comparisons.items() if k.endswith("." + PRIMARY_METRIC)
    }
    summary = {
        "experiment": "cascading_heldout_critic",
        "source_run": run_dir.name,
        "seeds": [int(s) for s in seeds],
        "critic": critic.describe(),
        "burst_critic_model": BURST_CRITIC_MODEL,
        "primary_metric": PRIMARY_METRIC,
        "statistics": {
            "method": "exact two-sided sign-flip p; paired-t 95% interval",
            "comparisons": comparisons,
            "holm_primary": holm_adjust(primary),
        },
        "per_seed": per_seed,
        "wall_time_s": float(time.perf_counter() - t0),
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_provenance(path, build_provenance({"args": vars(args)}, repo_root=REPO_ROOT))
    for k, v in comparisons.items():
        print(f"{k}: diff={v.get('mean_diff', float('nan')):+.4f} p={v['p_two_sided']:.4f} wins={v['a_wins']}/{v['n']}")


if __name__ == "__main__":
    main()

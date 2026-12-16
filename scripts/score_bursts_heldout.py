r"""Score stored exaptation bursts and their budget-matched direct searches with the held-out critic.

The budget-matched control of Paper 1 pairs, for each concept and seed, an exaptation burst seeded
from an archived stepping stone with a from-scratch search given the same evaluation budget. Both
were scored by ``u_detail_eot``, the bursts' own objective. This script rescores the stored final
genomes (and the bursts' starting genomes) with :class:`HeldOutDetailCritic`: a different CLIP
checkpoint, different prompt templates and negatives, and different view offsets. No search is
repeated. Comparisons are paired by seed (per concept, and pooled as the per-seed mean over concepts),
with the exact two-sided sign-flip p and a paired-t 95% interval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.cppn import CPPNRenderer  # noqa: E402
from efe_picbreeder.diagnostics.heldout_critic import HeldOutDetailCritic  # noqa: E402
from efe_picbreeder.provenance import build_provenance, write_provenance  # noqa: E402
from efe_picbreeder.stats import paired_comparison  # noqa: E402

BURST_CRITIC_MODEL = "openai/clip-vit-base-patch16"  # run_exaptation_bursts.py scores with ViT-B/16
DEFAULT_HELDOUT_MODEL = "openai/clip-vit-base-patch32"


def load_result(path: Path) -> Any:
    """Load a stored ``ExaptationBurstResult`` (written by this project's own burst script)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def parse_run_name(stem: str) -> tuple[str, str, int]:
    """``apple_scratch_matched_seed137`` -> (``apple``, ``scratch``, 137); ``apple_seed137`` -> (``apple``, ``burst``, 137)."""
    head, seed = stem.rsplit("_seed", 1)
    if head.endswith("_scratch_matched"):
        return head[: -len("_scratch_matched")], "scratch", int(seed)
    return head, "burst", int(seed)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", type=str, default="outputs/paper1/phase11_exaptation/budget_matched/runs")
    p.add_argument("--output-dir", type=str, default="outputs/paper1/phase11_exaptation_heldout_b32")
    p.add_argument("--heldout-critic-model", type=str, default=DEFAULT_HELDOUT_MODEL)
    p.add_argument("--heldout-critic-views", type=int, default=4)
    p.add_argument("--heldout-critic-view-seed", type=int, default=8819)
    p.add_argument("--num-threads", type=int, default=4)
    args = p.parse_args(argv)
    if args.heldout_critic_model == BURST_CRITIC_MODEL:
        raise SystemExit(f"--heldout-critic-model must differ from the burst critic {BURST_CRITIC_MODEL!r}")
    torch.set_num_threads(int(args.num_threads))
    t0 = time.perf_counter()
    runs_dir = Path(args.runs_dir) if Path(args.runs_dir).is_absolute() else REPO_ROOT / args.runs_dir
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    critic = HeldOutDetailCritic.from_clip(
        args.heldout_critic_model, device="cpu",
        num_views=int(args.heldout_critic_views), view_seed=int(args.heldout_critic_view_seed),
    )

    rows: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
    renderers: dict[int, CPPNRenderer] = {}
    for pt in sorted(runs_dir.glob("*.pt")):
        name, kind, seed = parse_run_name(pt.stem)
        res = load_result(pt)
        concept = str(res.target_concept)
        cppn_cfg = res.config.to_cppn_config()
        key = int(cppn_cfg.render_size)
        if key not in renderers:
            renderers[key] = CPPNRenderer(cppn_cfg, device="cpu")
        genomes = [res.before_snapshot.genome, res.final_snapshot.genome]
        imgs = renderers[key].render_batch(genomes, render_size=key)
        out = critic.score_images(imgs, [concept, concept])
        rows.setdefault(name, {}).setdefault(kind, {})[seed] = {
            "concept": concept,
            "heldout_margin_before": float(out["heldout_margin"][0]),
            "heldout_margin_final": float(out["heldout_margin"][1]),
            "u_detail_eot_final": float(res.final_snapshot.u_detail_eot),
        }
        print(f"[bursts-heldout] {name} {kind} seed={seed}: final={float(out['heldout_margin'][1]):+.4f}", flush=True)

    comparisons: dict[str, Any] = {}
    pooled_b: dict[int, list[float]] = {}
    pooled_s: dict[int, list[float]] = {}
    for name, kinds in sorted(rows.items()):
        seeds = sorted(set(kinds.get("burst", {})) & set(kinds.get("scratch", {})))
        b = [kinds["burst"][s]["heldout_margin_final"] for s in seeds]
        sc = [kinds["scratch"][s]["heldout_margin_final"] for s in seeds]
        before = [kinds["burst"][s]["heldout_margin_before"] for s in seeds]
        if seeds:
            comparisons[f"{name}.burst_vs_scratch_final"] = paired_comparison(b, sc)
            comparisons[f"{name}.burst_final_vs_before"] = paired_comparison(b, before)
        for s, vb, vs in zip(seeds, b, sc):
            pooled_b.setdefault(s, []).append(vb)
            pooled_s.setdefault(s, []).append(vs)
    common = sorted(s for s in pooled_b if len(pooled_b[s]) == len(rows))
    if common:
        comparisons["pooled.burst_vs_scratch_final"] = paired_comparison(
            [sum(pooled_b[s]) / len(pooled_b[s]) for s in common],
            [sum(pooled_s[s]) / len(pooled_s[s]) for s in common],
        )

    summary = {
        "experiment": "exaptation_bursts_heldout_critic",
        "critic": critic.describe(),
        "burst_critic_model": BURST_CRITIC_MODEL,
        "statistics": {"method": "exact two-sided sign-flip p; paired-t 95% interval", "comparisons": comparisons},
        "per_run": rows,
        "wall_time_s": float(time.perf_counter() - t0),
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_provenance(path, build_provenance({"args": vars(args)}, repo_root=REPO_ROOT))
    for k, v in comparisons.items():
        print(f"{k}: diff={v['mean_diff']:+.4f} p={v['p_two_sided']:.4f} wins={v['a_wins']}/{v['n']}")


if __name__ == "__main__":
    main()

r"""Replay of the Table 1 RFF-BLR runs with every individual logged, for parent-to-child statistics.

The stored runs keep the embeddings of the $M = 12$ winners of each generation only, so a child's
embedding is known only if the child was itself selected. A model of what follows from choosing a
parent needs all $N = 48$ children. This script reruns ``configs/default_rff_dinov2.yaml`` at the
Table 1 budget with the observer wrapped in :class:`RecordingObserver` and writes, per run, one
``lineage_log.pt`` holding for every generation $g$ and individual $j$:

``genome_id``, ``parent1_id``, ``parent2_id``   ids; ``parent2_id`` is $-1$ without crossover;
``is_clone``, ``selected``                       elitism-clone flag and winner flag;
``embeddings``                                   DINOv2 embedding $z_{g,j} \in \mathbb{R}^{384}$ of the unshifted view;
``jitter_var``                                   $\frac{1}{V}\sum_v \|z^{(v)} - \bar z\|^2$ over the $V = 2$ views;
``score``, ``epistemic``, ``aleatoric``          the selector's outputs;
``clip_embeddings``, ``u_broad``, ``objectness_margin``
                                                 CLIP ViT-B/32 embedding and the objectness utility
                                                 of the unshifted view (24 object and 6 abstract
                                                 prompts, $\tau = 20$); not used by the selector;
``num_nodes``, ``num_conns``                     genome size.

The wrapper and the CLIP pass draw no random numbers, so each run makes the selections of the
stored run of the same seed; the winner archive is compared with the stored one and the result is
written to ``run_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import ExperimentConfig, load_config
from efe_picbreeder.cppn import Genome
from efe_picbreeder.diagnostics.semantic_emergence import CLIPSemanticScorer, compute_broad_pragmatic_utility
from efe_picbreeder.encoder import DINOv2Encoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.engine.runner import build_observer
from efe_picbreeder.observer.recording import RecordingObserver
from efe_picbreeder.provenance import build_provenance, write_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG = "configs/default_rff_dinov2.yaml"
STORED_REGIME = "full_rff_blr"
ELITISM_CLONE_FLAG = "_is_elitism_clone"
SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]


def build_cfg(seed: int, *, pop_size: int, num_parents: int, generations: int, render_size: int, exp_name: str) -> ExperimentConfig:
    """The stored RFF-BLR config with the Table 1 budget overrides of ``run_ablations.py``."""
    cfg = load_config(REPO_ROOT / BASE_CONFIG)
    cfg.evolution.seed = int(seed)
    cfg.evolution.pop_size = int(pop_size)
    cfg.evolution.generations = int(generations)
    cfg.evolution.device = "cpu"
    cfg.cppn.render_size = int(render_size)
    cfg.selection.num_parents = int(num_parents)
    cfg.encoder.cpu_bf16 = True
    cfg.observer.update_steps = 10
    cfg.diagnostics.exp_name = exp_name
    cfg.diagnostics.grid_interval = 20
    cfg.diagnostics.checkpoint_interval = int(generations)
    cfg.diagnostics.revisit_min_gen_gap = 10
    cfg.diagnostics.revisit_cos_threshold = 0.95
    return cfg


def run_one(seed: int, encoder: DINOv2Encoder, clip: CLIPSemanticScorer | None, output_dir: Path, stored_dir: Path | None,
            *, pop_size: int, num_parents: int, generations: int, render_size: int) -> dict[str, Any]:
    name = f"rff_blr_logged_seed{seed}"
    run_dir = output_dir / "runs" / name
    cfg = build_cfg(seed, pop_size=pop_size, num_parents=num_parents, generations=generations,
                    render_size=render_size, exp_name=name)
    recorder = RecordingObserver(build_observer(cfg, embed_dim=encoder.dim, device=torch.device("cpu"), encoder=encoder))
    runner = EvolutionRunner(cfg, encoder=encoder, observer=recorder, run_dir=run_dir)

    rows: dict[str, list[torch.Tensor]] = {}

    def _put(key: str, value: torch.Tensor) -> None:
        rows.setdefault(key, []).append(value.detach().cpu())

    def _on_gen(gen: int, population: list[Genome], winner_idx: list[int], images: torch.Tensor, **_: Any) -> None:
        batch, scores = recorder.last_batch, recorder.last_scores
        if batch is None or scores is None or len(batch) != len(population):
            raise RuntimeError(f"generation {gen}: the recorded batch does not match the population")
        n = len(population)
        parents = [tuple(int(p) for p in g.parent_ids) for g in population]
        _put("genome_id", torch.tensor([int(g.genome_id) for g in population], dtype=torch.long))
        _put("parent1_id", torch.tensor([p[0] if len(p) > 0 else -1 for p in parents], dtype=torch.long))
        _put("parent2_id", torch.tensor([p[1] if len(p) > 1 else -1 for p in parents], dtype=torch.long))
        _put("is_clone", torch.tensor([bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in population]))
        selected = torch.zeros(n, dtype=torch.bool)
        selected[torch.as_tensor(list(winner_idx), dtype=torch.long)] = True
        _put("selected", selected)
        _put("embeddings", batch.embeddings.float())  # (N, d)
        _put("jitter_var", (batch.jitter_var if batch.jitter_var is not None else torch.full((n,), float("nan"))).float())
        _put("score", scores.score.float())
        _put("epistemic", scores.epistemic.float())
        _put("aleatoric", scores.aleatoric.float())
        _put("num_nodes", torch.tensor([len(g.nodes) for g in population], dtype=torch.int16))
        _put("num_conns", torch.tensor([len(g.enabled_connections()) for g in population], dtype=torch.int16))
        if clip is not None:
            z_clip = clip.encode(images).detach().cpu()  # (N, 512), unit rows
            util = compute_broad_pragmatic_utility(z_clip, clip.object_text_embeds, clip.abstract_text_embeds, tau=clip.tau)
            _put("clip_embeddings", z_clip.to(torch.float16))
            _put("u_broad", util["u_broad"].float())
            _put("objectness_margin", util["objectness_margin"].float())

    t0 = time.perf_counter()
    runner.run(verbose=False, on_generation_end=_on_gen)
    wall = time.perf_counter() - t0

    log = {key: torch.stack(vals, dim=0) for key, vals in rows.items()}  # each (G, N, ...)
    log["seed"] = int(seed)
    torch.save(log, run_dir / "lineage_log.pt")

    reproduces: bool | None = None
    if stored_dir is not None:
        stored_ckpt = stored_dir / "runs" / f"{STORED_REGIME}_seed{seed}" / "checkpoints" / f"gen_{generations - 1:04d}.pt"
        if stored_ckpt.exists():
            mine = torch.load(run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt", map_location="cpu", weights_only=True)
            theirs = torch.load(stored_ckpt, map_location="cpu", weights_only=True)
            reproduces = bool(torch.equal(mine["archive_embeddings"], theirs["archive_embeddings"]))
    summary = {
        "name": name, "seed": int(seed), "generations": int(generations), "pop_size": int(pop_size),
        "num_parents": int(num_parents), "wall_time_s": float(wall), "num_threads": int(torch.get_num_threads()),
        "clip_logged": clip is not None, "archive_equals_stored_run": reproduces, "config": cfg.to_dict(),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/lineage_logging_10seed")
    parser.add_argument("--stored-dir", type=str, default="outputs/paper1/ablations_10seed")
    parser.add_argument("--no-clip", action="store_true", help="Skip the CLIP utility of every individual.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))

    def _path(s: str) -> Path:
        q = Path(s)
        return q if q.is_absolute() else REPO_ROOT / q

    output_dir, stored_dir = _path(args.output_dir), _path(args.stored_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)
    clip = None if args.no_clip else CLIPSemanticScorer(model_name="openai/clip-vit-base-patch32", device="cpu", cpu_bf16=True)

    t_all = time.perf_counter()
    for i, seed in enumerate(args.seeds, start=1):
        run_dir = output_dir / "runs" / f"rff_blr_logged_seed{seed}"
        done = (run_dir / "run_summary.json").exists() and (run_dir / "lineage_log.pt").exists()
        if args.resume and done:
            stored = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            if int(stored["generations"]) == int(args.generations) and bool(stored["clip_logged"]) == (clip is not None):
                print(f"[{i}/{len(args.seeds)}] seed={seed} reused", flush=True)
                continue
        s = run_one(int(seed), encoder, clip, output_dir, stored_dir, pop_size=args.pop_size, num_parents=args.num_parents,
                    generations=args.generations, render_size=args.render_size)
        print(f"[{i}/{len(args.seeds)}] seed={seed} wall={s['wall_time_s']:.1f}s archive equals stored run: "
              f"{s['archive_equals_stored_run']}; elapsed {time.perf_counter() - t_all:.0f}s", flush=True)

    manifest = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((output_dir / "runs").glob("*/run_summary.json"))]
    slim = [{k: v for k, v in m.items() if k != "config"} for m in manifest]
    out = output_dir / "run_manifest.json"
    out.write_text(json.dumps({"runs": slim}, indent=2), encoding="utf-8")
    write_provenance(out, build_provenance({"seeds": [int(s) for s in args.seeds], "generations": int(args.generations),
                                            "base_config": BASE_CONFIG}, repo_root=REPO_ROOT))
    print(f"done: {len(args.seeds)} runs in {time.perf_counter() - t_all:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()

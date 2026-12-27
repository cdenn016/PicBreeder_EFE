r"""Selector-ablated NEAT controls for the UFR attribution (stage 2 control 1, Paper 1).

The UFR claim compares EFE-evolved CPPNs only with dense SGD twins, so a difference could come from
NEAT rather than from the selector. This script evolves CPPNs under identical NEAT and CPPN settings
and the same evaluation budget with each selector arm

    efe_rff_blr, uniform_random, knn_novelty, rnd, pixel_surprisal

(``--arms`` picks a subset), collects every arm's winners from the last ``--winner-window``
generations, selects ``--genomes-per-seed`` genomes per arm at matched hidden-node count, and runs the
structural-only layerized UFR audit (novel maps, hidden symmetry, column sweeps, dense and sparse
masked forgetting) on each genome and on ``--num-twins`` independently seeded SGD twins of it.
Statistics use seeds as the unit and go through :mod:`efe_picbreeder.stats`; every cached artifact
carries a provenance record from :mod:`efe_picbreeder.provenance`.

Twin fit: a genome is excluded from the novel-map and forgetting comparisons if any of its K dense twins
(sparse twins, for sparse forgetting) misses the fit floor, that is has R^2 < 0.95 on the evolved image
(``R2_MIN`` in :mod:`efe_picbreeder.diagnostics.twin_parity`). ``summary.json`` reports the excluded counts per arm
and twin family and the R^2 and PSNR of every twin under ``statistics.parity``. The
``--*twin-target-psnr`` flags only steer twin training restarts.

Fine-tuning that did not lower the error inside the mask measures no forgetting. ``statistics.edit_learned`` lists
those runs and repeats the forgetting comparisons without them. At the default ``--forget-lr`` of 3e-3, the rate of
the stored runs, most uniform-random genomes diverge; ``configs/reruns/selector_ablated_ufr_lr1e-4.yaml`` sets 1e-4.

Only the observer, encoder and (for the uniform arm) selection mode differ between arms; NEAT, CPPN,
Boltzmann temperature, population, parents and generations are copied from the EFE config.

Usage::

    python scripts/run_selector_ablated_ufr.py --seed-preset dev5 --num-twins 3
    python scripts/run_selector_ablated_ufr.py --arms efe_rff_blr uniform_random --seeds 42 137
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence


def _early_threads(argv: list[str], default: int = 4) -> int:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return max(1, int(argv[i + 1]))
        if tok.startswith("--num-threads="):
            return max(1, int(tok.split("=", 1)[1]))
    return default


if __name__ == "__main__":
    _NT = _early_threads(sys.argv[1:])
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = str(_NT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import ExperimentConfig, load_config, resolve_device  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.twin_parity import parity_criterion  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import (  # noqa: E402
    REFERENCE_ARM,
    SELECTOR_ARM_BY_NAME,
    SELECTOR_ARMS,
    SelectorArm,
    aggregate_selector_ufr,
    audit_genome_against_twins,
    genome_signature,
    match_genomes_by_size,
    parse_args_with_config,
)
from efe_picbreeder.encoder import BaseEncoder, PixelEncoder  # noqa: E402
from efe_picbreeder.engine import EvolutionRunner  # noqa: E402
from efe_picbreeder.provenance import (  # noqa: E402
    build_provenance,
    config_hash,
    config_matches_ignoring_code,
    read_provenance,
    run_is_reusable,
    write_provenance,
)
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS: list[int] = [42, 137, 256, 512, 1024]
BASE_CONFIG = "configs/default_rff_dinov2.yaml"


def build_arm_config(
    arm: SelectorArm,
    base_cfg: ExperimentConfig,
    *,
    seed: int,
    generations: int,
    pop_size: int,
    num_parents: int,
    render_size: int,
    update_steps: int,
    device: str,
    rff_dim: int | None = None,
    uniform_one_parent: bool = False,
) -> ExperimentConfig:
    """Arm config: observer and encoder from the arm's YAML, everything evolutionary from ``base_cfg``."""
    cfg = load_config(REPO_ROOT / arm.config)
    cfg.neat = copy.deepcopy(base_cfg.neat)
    cfg.cppn = copy.deepcopy(base_cfg.cppn)
    cfg.selection = copy.deepcopy(base_cfg.selection)
    if arm.selection_mode is not None:
        cfg.selection.mode = arm.selection_mode
        if uniform_one_parent and arm.selection_mode == "uniform":
            cfg.neat.tie_inherits_both = False  # otherwise every child gets all genes of both parents, and networks grow
    cfg.selection.num_parents = int(num_parents)
    cfg.evolution.seed = int(seed)
    cfg.evolution.generations = int(generations)
    cfg.evolution.pop_size = int(pop_size)
    cfg.evolution.device = str(device)
    cfg.cppn.render_size = int(render_size)
    cfg.observer.update_steps = int(update_steps)
    if rff_dim is not None:
        cfg.observer.rff_dim = int(rff_dim)
    cfg.diagnostics.exp_name = arm.name
    cfg.diagnostics.grid_interval = 0
    cfg.diagnostics.checkpoint_interval = int(generations)
    cfg.diagnostics.revisit_min_gen_gap = 10
    return cfg


def evolve_arm(
    cfg: ExperimentConfig,
    encoder: BaseEncoder,
    run_dir: Path,
    *,
    winner_window: int,
    rank_fidelity_interval: int = 0,
) -> list[tuple[Genome, float]]:
    """Run one arm and return ``(genome, selector score)`` for every winner of the last generations."""
    gens = int(cfg.evolution.generations)
    start = max(0, gens - int(winner_window))
    pool: list[tuple[Genome, float]] = []

    def _on_gen(gen: int, population: list[Genome], winner_idx: list[int], scores: Any, images: torch.Tensor, record: dict[str, Any]) -> None:
        if gen < start:
            return
        sc = scores.score.detach().double().cpu()
        for i in winner_idx:
            pool.append((population[i].clone(), float(sc[i].item())))

    runner = EvolutionRunner(cfg, encoder=encoder, run_dir=run_dir, rank_fidelity_interval=rank_fidelity_interval)
    runner.run(verbose=False, on_generation_end=_on_gen)
    return pool


def _encoder_identity(enc: BaseEncoder) -> dict[str, Any]:
    return {
        "class": type(enc).__name__,
        "dim": int(enc.dim),
        "model_name": str(getattr(enc, "model_name", "")),
        "normalize": bool(getattr(enc, "normalize", True)),
    }


def _audit_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "num_twins": int(args.num_twins),
        "render_size": int(args.render_size),
        "num_sweeps": int(args.num_sweeps),
        "forget_steps": int(args.forget_steps),
        "forget_lr": float(args.forget_lr),
        "dense_twin_steps": int(args.twin_steps),
        "dense_twin_lr": float(args.twin_lr),
        "dense_twin_target_psnr": float(args.twin_target_psnr),
        "dense_twin_max_restarts": int(args.twin_max_restarts),
        "include_sparse": not bool(args.no_sparse),
        "sparse_twin_steps": int(args.sparse_twin_steps),
        "sparse_twin_lr": float(args.sparse_twin_lr),
        "sparse_twin_target_psnr": float(args.sparse_twin_target_psnr),
        # recorded only when set, so that the settings of stored runs still match
        **({"sparse_depth_blocks": True} if getattr(args, "depth_blocked_sparse_twins", False) else {}),
        **({"twin_workers": int(args.twin_workers)} if getattr(args, "twin_workers", 1) > 1 else {}),
    }


def _refuse_to_replace(path: Path, reused: bool, reason: str) -> None:
    """Stop before a stored file is computed again and written over."""
    if path.exists() and not reused:
        raise SystemExit(f"{path} exists and is not reused ({reason}); pass --resume, choose another --output-dir, or --reaggregate for new statistics")


def run_selector_ablated_ufr(
    args: argparse.Namespace,
    *,
    evolution_encoders: dict[str, BaseEncoder] | None = None,
    audit_encoder: BaseEncoder | None = None,
) -> dict[str, Any]:
    """Evolve every arm for every seed, audit size-matched winners against twins, write the summary.

    ``evolution_encoders`` maps ``"dinov2"``/``"pixel"`` to encoder objects (tests pass small pixel
    encoders); by default DINOv2-small and a 32 px pixel encoder are loaded.
    """
    seeds = resolve_seeds(args.seeds, args.seed_preset, DEFAULT_SEEDS)
    arms = [SELECTOR_ARM_BY_NAME[a] for a in args.arms]
    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_kw = _audit_kwargs(args)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        if json.loads(summary_path.read_text(encoding="utf-8"))["protocol"]["audit"] != audit_kw:
            raise SystemExit(f"{out_dir} holds a run with other audit settings; choose another --output-dir")
        if not args.resume:
            raise SystemExit(f"{summary_path} exists; pass --resume or choose another --output-dir")
    base_cfg = load_config(REPO_ROOT / BASE_CONFIG)

    if evolution_encoders is None:
        from efe_picbreeder.encoder import DINOv2Encoder

        dino = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls", cpu_bf16=True)
        evolution_encoders = {"dinov2": dino, "pixel": PixelEncoder(target_size=32, device=device)}
    if audit_encoder is None:
        audit_encoder = evolution_encoders["dinov2"]

    audit_cppn = copy.deepcopy(base_cfg.cppn)
    audit_cppn.render_size = int(args.render_size)
    renderer = CPPNRenderer(audit_cppn, device=device)

    records_by_arm: dict[str, list[dict[str, Any]]] = {a.name: [] for a in arms}
    match_reports: dict[str, Any] = {}
    evo_shas: dict[str, str] = {}
    evo_commit_drift: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()

    for seed in seeds:
        pools: dict[str, list[tuple[Genome, float]]] = {}
        for arm in arms:
            cfg = build_arm_config(
                arm,
                base_cfg,
                seed=seed,
                generations=args.generations,
                pop_size=args.pop_size,
                num_parents=args.num_parents,
                render_size=args.render_size,
                update_steps=args.update_steps,
                device=str(device),
                rff_dim=args.rff_dim,
                uniform_one_parent=bool(getattr(args, "uniform_one_parent", False)),
            )
            enc = evolution_encoders["pixel" if cfg.encoder.backend == "pixel" else "dinov2"]
            run_dir = out_dir / "runs" / f"{arm.name}_seed{seed}"
            pool_path = run_dir / "winner_pool.json"
            prov = build_provenance(
                {
                    "cfg": cfg.to_dict(),
                    "winner_window": int(args.winner_window),
                    "rank_fidelity_interval": int(args.rank_fidelity_interval),
                    "encoder": _encoder_identity(enc),
                },
                repo_root=REPO_ROOT,
            )
            evo_shas[f"{arm.name}_seed{seed}"] = prov["sha256"]
            reusable, reason = run_is_reusable(pool_path, prov) if pool_path.exists() else (False, "missing")
            if args.resume and not reusable and getattr(args, "reuse_evolution_across_commits", False):
                stored = read_provenance(pool_path) if pool_path.exists() else None
                if config_matches_ignoring_code(stored, prov):
                    reusable = True
                    evo_commit_drift[f"{arm.name}_seed{seed}"] = {
                        "stored_git_commit": stored.get("git_commit"),
                        "stored_code_diff_sha256": stored.get("code_diff_sha256"),
                        "current_git_commit": prov.get("git_commit"),
                    }
            _refuse_to_replace(pool_path, args.resume and reusable, reason)
            if args.resume and reusable:
                payload = json.loads(pool_path.read_text(encoding="utf-8"))
                pools[arm.name] = [(Genome.from_dict(e["genome"]), float(e["score"])) for e in payload["pool"]]
                print(f"[selector-ufr] reuse {arm.name} seed={seed} ({len(pools[arm.name])} winners)", flush=True)
                continue
            print(f"[selector-ufr] evolve {arm.name} seed={seed} ({reason})", flush=True)
            pool = evolve_arm(
                cfg,
                enc,
                run_dir,
                winner_window=args.winner_window,
                rank_fidelity_interval=args.rank_fidelity_interval,
            )
            run_dir.mkdir(parents=True, exist_ok=True)
            pool_path.write_text(
                json.dumps({"pool": [{"genome": g.to_dict(), "score": sc} for g, sc in pool]}, default=float),
                encoding="utf-8",
            )
            write_provenance(pool_path, prov)
            pools[arm.name] = pool

        selected, report = match_genomes_by_size(
            pools, int(args.genomes_per_seed), target_hidden=args.target_hidden, min_hidden=1
        )
        match_reports[str(seed)] = report

        for arm in arms:
            for rank, genome in enumerate(selected[arm.name]):
                audit_path = out_dir / "audits" / f"{arm.name}_seed{seed}_g{rank}.json"
                prov = build_provenance(
                    {
                        "audit": audit_kw,
                        "genome_signature": config_hash(genome_signature(genome)),
                        "audit_encoder": _encoder_identity(audit_encoder),
                        "twin_seed_base": int(seed) * 100 + rank,
                    },
                    repo_root=REPO_ROOT,
                    upstream={"evolution": evo_shas[f"{arm.name}_seed{seed}"]},
                )
                reusable, reason = run_is_reusable(audit_path, prov) if audit_path.exists() else (False, "missing")
                _refuse_to_replace(audit_path, args.resume and reusable, reason)
                if args.resume and reusable:
                    audit = json.loads(audit_path.read_text(encoding="utf-8"))
                else:
                    print(
                        f"[selector-ufr] audit {arm.name} seed={seed} genome={genome.genome_id} "
                        f"hidden={len(genome.hidden_ids())} twins={args.num_twins}",
                        flush=True,
                    )
                    audit = audit_genome_against_twins(
                        genome,
                        renderer,
                        audit_encoder,
                        twin_seed_base=int(seed) * 100 + rank,
                        sweep_seed=1000 + int(seed),
                        twin_dir=audit_path.with_suffix(""),
                        **audit_kw,
                    )
                    audit_path.parent.mkdir(parents=True, exist_ok=True)
                    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
                    write_provenance(audit_path, prov)
                records_by_arm[arm.name].append({"seed": int(seed), "rank": rank, "audit": audit})

    reference = REFERENCE_ARM if REFERENCE_ARM in records_by_arm else arms[0].name
    stats = aggregate_selector_ufr(records_by_arm, seeds, reference_arm=reference)
    summary = {
        "experiment": "selector_ablated_ufr",
        "seeds": [int(s) for s in seeds],
        "arms": [a.name for a in arms],
        "protocol": {
            "base_config": BASE_CONFIG,
            "generations": int(args.generations),
            "pop_size": int(args.pop_size),
            "num_parents": int(args.num_parents),
            "render_size": int(args.render_size),
            "winner_window": int(args.winner_window),
            "genomes_per_seed": int(args.genomes_per_seed),
            "target_hidden": args.target_hidden,
            "audit": audit_kw,
            "twin_parity": parity_criterion(),
        },
        "size_matching": match_reports,
        "evolution_reused_across_commits": evo_commit_drift,
        "statistics": stats,
        "records": records_by_arm,
        "wall_time_s": float(time.perf_counter() - t0),
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_provenance(
        summary_path,
        build_provenance(
            {"protocol": summary["protocol"], "seeds": summary["seeds"], "arms": summary["arms"]},
            repo_root=REPO_ROOT,
            upstream=evo_shas,
        ),
    )
    for arm_name, fams in stats["parity"]["per_arm"].items():
        for fam, fs in fams.items():
            print(
                f"[selector-ufr] parity {arm_name} {fam} twins: excluded {fs['num_excluded']}/{fs['num_genomes']} genomes",
                flush=True,
            )
    for arm_name, fams in stats["edit_learned"]["per_arm"].items():
        for fam, fs in fams.items():
            print(
                f"[selector-ufr] edit {arm_name} {fam} fine-tuning: not learned in {fs['num_not_learned']}/{fs['num_runs']} runs",
                flush=True,
            )
    print(f"[selector-ufr] wrote {summary_path}", flush=True)
    return summary


def reaggregate_summary(out_dir: Path) -> dict[str, Any]:
    """Recompute ``statistics`` of an existing ``summary.json`` from its stored audit records.

    Nothing is evolved or audited. The previous summary and its provenance record are kept once as
    ``summary.pre_reaggregate.json`` (and its sidecar); the new provenance names the previous record's
    hash and keeps its upstream evolution hashes.
    """
    from efe_picbreeder.provenance import read_provenance

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    old_prov = read_provenance(summary_path) or {}
    backup = out_dir / "summary.pre_reaggregate.json"
    if not backup.exists():
        backup.write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")
        if old_prov:
            write_provenance(backup, old_prov)
    records_by_arm = summary["records"]
    seeds = [int(s) for s in summary["seeds"]]
    reference = REFERENCE_ARM if REFERENCE_ARM in records_by_arm else next(iter(records_by_arm))
    # The stored table keeps the fit rule it was made with; without a stored rule the present one applies.
    rule = summary["protocol"].get("twin_parity") or parity_criterion()
    summary["statistics"] = aggregate_selector_ufr(records_by_arm, seeds, reference_arm=reference, r2_min=rule["r2_min"], psnr_min=rule["psnr_min_db"])
    summary_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_provenance(
        summary_path,
        build_provenance(
            {
                "protocol": summary["protocol"],
                "seeds": summary["seeds"],
                "arms": summary["arms"],
                "reaggregated_from": old_prov.get("sha256"),
            },
            repo_root=REPO_ROOT,
            upstream=old_prov.get("upstream") or {},
        ),
    )
    ill = summary["statistics"]["fp32_ill_conditioned"]["genomes"]
    print(f"[selector-ufr] reaggregated {summary_path}; float32 ill-conditioned genomes excluded: {len(ill)}", flush=True)
    for g in ill:
        print(
            f"[selector-ufr]   {g['arm']} seed={g['seed']} genome={g['genome_id']} "
            f"sensitivity={g['layerize_fp32_sensitivity']:.3e}",
            flush=True,
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arms", nargs="+", default=[a.name for a in SELECTOR_ARMS], choices=[a.name for a in SELECTOR_ARMS])
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    add_seed_preset_argument(p)
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--pop-size", type=int, default=48)
    p.add_argument("--num-parents", type=int, default=12)
    p.add_argument("--render-size", type=int, default=112)
    p.add_argument("--update-steps", type=int, default=10, help="RND ensemble update steps (as run_ablations).")
    p.add_argument("--rff-dim", type=int, default=None, help="Override observer.rff_dim (default: config value).")
    p.add_argument("--winner-window", type=int, default=10, help="Pool winners from the last N generations.")
    p.add_argument("--genomes-per-seed", type=int, default=1, help="Size-matched genomes audited per arm and seed.")
    p.add_argument("--target-hidden", type=float, default=None, help="Hidden-node target (default: pooled median).")
    p.add_argument("--num-twins", type=int, default=3, help="Independently seeded SGD twins per genome (K).")
    p.add_argument("--twin-steps", type=int, default=6000)
    p.add_argument("--twin-lr", type=float, default=3e-3)
    p.add_argument("--twin-target-psnr", type=float, default=40.0)
    p.add_argument("--twin-max-restarts", type=int, default=3)
    p.add_argument("--no-sparse", action="store_true", help="Skip the sparse-DAG twins and sparse forgetting.")
    p.add_argument("--sparse-twin-steps", type=int, default=1500)
    p.add_argument("--sparse-twin-lr", type=float, default=0.02)
    p.add_argument("--sparse-twin-target-psnr", type=float, default=40.0)
    p.add_argument("--depth-blocked-sparse-twins", action="store_true", help="Faster sparse-twin training; other rounding.")
    p.add_argument("--twin-workers", type=int, default=1, help="Train the twins of a genome in this many single-thread processes (at most 8).")
    p.add_argument("--uniform-one-parent", action="store_true",
                   help="Uniform-random arm: one parent supplies the unmatched genes of a tie, so that its networks stay matched in size.")
    p.add_argument("--num-sweeps", type=int, default=16)
    p.add_argument("--forget-steps", type=int, default=150)
    p.add_argument("--forget-lr", type=float, default=3e-3, help="Learning rate of the masked fine-tuning (stored runs: 3e-3).")
    p.add_argument("--rank-fidelity-interval", type=int, default=0)
    p.add_argument("--output-dir", type=str, default="outputs/paper1/selector_ablated_ufr")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="Reuse runs and audits whose provenance matches.")
    p.add_argument(
        "--reuse-evolution-across-commits",
        action="store_true",
        help="With --resume, also reuse stored evolution runs whose configuration matches but whose code "
        "commit differs (so the audit runs on the same genomes); the stored commits are recorded in "
        "summary.json under evolution_reused_across_commits.",
    )
    p.add_argument(
        "--reaggregate",
        action="store_true",
        help="Recompute the statistics of an existing summary.json in --output-dir from its stored audit "
        "records, without evolving or auditing anything.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args_with_config(build_parser(), argv)
    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.reaggregate:
        out_dir = Path(args.output_dir)
        reaggregate_summary(out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir)
        return
    run_selector_ablated_ufr(args)


if __name__ == "__main__":
    main()

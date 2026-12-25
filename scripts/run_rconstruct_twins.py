r"""Gradient-trained dense twins for the random sparse DAGs of the selection-versus-growth factorial.

The factorial (``docs/prereg-selection-vs-growth-factorial_2026-12-15.md``) found that random sparse
DAGs at the matched size (R-CONSTRUCT, $N=23$ hidden nodes, $E=74$ connections) reach the novel-map
fraction and symmetry energy measured on evolved genomes. Its design lists twins of these networks as
a secondary check, because the Paper 1 claim compares evolved networks with gradient-trained twins,
not with absolute levels. This script regenerates the R-CONSTRUCT networks exactly (same RNG streams
as ``run_selection_growth_factorial.py``), verifies them against the stored factorial audits, and
audits them with dense twins under the selector-table protocol (three twins, 6,000 Adam steps at
$3\times10^{-3}$, up to three restarts toward 40 dB, the same fit floor).

Statistics reuse :func:`aggregate_selector_ufr` with two arms: the RFF-BLR genomes of the retrained
selector table (reference) and the R-CONSTRUCT networks, so that both the evolved-versus-twin effect
within each arm and the difference of effects between arms are paired by seed.

The probe settings (render size, sweeps, steps and learning rate of the fine-tuning) are those of the
factorial and must be those of the selector table too. Stored audits are reused with ``--resume`` and only
if they were made with the present settings; the statistics then keep the fit rule of the stored summary.
The weights of the twins are stored beside each audit.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.config import load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker  # noqa: E402
from efe_picbreeder.diagnostics.selection_growth_factorial import random_sparse_dag  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import aggregate_selector_ufr, audit_genome_against_twins  # noqa: E402
from efe_picbreeder.diagnostics.twin_parity import PSNR_MIN, R2_MIN  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_matches_ignoring_code, read_provenance, write_provenance  # noqa: E402

BASE_CONFIG = "configs/default_rff_dinov2.yaml"
FACTORIAL_SUMMARY = "outputs/paper1/selection_growth_factorial/summary.json"
SELECTOR_SUMMARY = "outputs/paper1/selector_ablated_ufr_dense_v2/summary.json"
REFERENCE_ARM = "efe_rff_blr"
ARM = "r_construct"
# Metrics that identify a regenerated genome with the one the factorial audited (deterministic in the genome).
IDENTITY_METRICS: tuple[str, ...] = ("num_novel_maps", "num_structural_novel", "raw_hidden_sym_energy")
# Settings of the audit that the reference arm must share.
SHARED_WITH_SELECTOR: tuple[str, ...] = (
    "num_twins", "dense_twin_steps", "dense_twin_lr", "dense_twin_target_psnr", "dense_twin_max_restarts", "render_size", "num_sweeps",
    "forget_steps", "forget_lr",
)


def regenerate_r_construct(cppn_cfg: Any, seed: int, n_hidden: int, n_conns: int, count: int) -> list[Genome]:
    """Redraw the factorial's R-CONSTRUCT genomes for ``seed``, in audit order.

    Mirrors ``run_selection_growth_factorial.main``: a fresh innovation tracker and
    ``random.Random(seed * 104_729 + 5)``, then ``count`` draws at ``(n_hidden, max(n_conns, 2N + n_out - 1))``.
    """
    tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
    rng = random.Random(int(seed) * 104_729 + 5)
    lo = 2 * int(n_hidden) + int(cppn_cfg.num_outputs) - 1
    return [random_sparse_dag(cppn_cfg, tracker, rng, num_hidden=int(n_hidden), num_conns=max(int(n_conns), lo)) for _ in range(count)]


def matches_factorial_audit(audit: Mapping[str, Any], stored: Mapping[str, Any], *, tol: float = 1e-6) -> bool:
    """Whether a fresh audit of a regenerated genome reproduces the factorial's stored audit."""
    if int(audit["num_hidden_nodes"]) != int(stored["num_hidden_nodes"]):
        return False
    if int(audit["num_enabled_conns"]) != int(stored["num_enabled_conns"]):
        return False
    for m in IDENTITY_METRICS:
        a, b = float(audit["evolved"][m]), float(stored["evolved"][m])
        if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b))):
            return False
    return True


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067])
    p.add_argument("--genomes-per-seed", type=int, default=1)
    p.add_argument("--num-twins", type=int, default=3)
    p.add_argument("--twin-steps", type=int, default=6000)
    p.add_argument("--twin-lr", type=float, default=3e-3)
    p.add_argument("--twin-target-psnr", type=float, default=40.0)
    p.add_argument("--twin-max-restarts", type=int, default=3)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--factorial-summary", type=str, default=FACTORIAL_SUMMARY)
    p.add_argument("--selector-summary", type=str, default=SELECTOR_SUMMARY)
    p.add_argument("--output-dir", type=str, default="outputs/paper1/rconstruct_twins")
    p.add_argument("--resume", action="store_true", help="Reuse the audits that were made with these settings and write summary.json again.")
    args = p.parse_args(argv)
    torch.set_num_threads(int(args.num_threads))

    def _path(s: str) -> Path:
        q = Path(s)
        return q if q.is_absolute() else REPO_ROOT / q

    out_dir = _path(args.output_dir)
    (out_dir / "audits").mkdir(parents=True, exist_ok=True)
    fact = json.loads(_path(args.factorial_summary).read_text(encoding="utf-8"))
    sel = json.loads(_path(args.selector_summary).read_text(encoding="utf-8"))
    proto = fact["protocol"]
    sel_audit = sel["protocol"]["audit"]
    audit_kw: dict[str, Any] = {
        "num_twins": int(args.num_twins),
        "render_size": int(proto["render_size"]),
        "num_sweeps": int(proto["num_sweeps"]),
        "forget_steps": int(proto["forget_steps"]),
        "forget_lr": float(proto["forget_lr"]),
        "dense_twin_steps": int(args.twin_steps),
        "dense_twin_lr": float(args.twin_lr),
        "dense_twin_target_psnr": float(args.twin_target_psnr),
        "dense_twin_max_restarts": int(args.twin_max_restarts),
        "include_sparse": False,
    }
    for k in SHARED_WITH_SELECTOR:
        if float(sel_audit[k]) != float(audit_kw[k]):
            raise SystemExit(f"audit setting {k}={audit_kw[k]} differs from the selector table's {sel_audit[k]}")
    out = out_dir / "summary.json"
    rule = {"r2_min": R2_MIN, "psnr_min_db": PSNR_MIN}
    if out.exists():
        before = json.loads(out.read_text(encoding="utf-8"))
        if before["audit"] != audit_kw:
            raise SystemExit(f"{out} was made with other audit settings; choose another --output-dir")
        if not args.resume:
            raise SystemExit(f"{out} exists; pass --resume or choose another --output-dir")
        rule = before["statistics"]["parity"]

    from efe_picbreeder.encoder import DINOv2Encoder

    base = load_config(REPO_ROOT / BASE_CONFIG)
    audit_cppn = copy.deepcopy(base.cppn)
    audit_cppn.render_size = int(proto["render_size"])
    renderer = CPPNRenderer(audit_cppn, device="cpu")
    dino = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", pooling="cls", cpu_bf16=True)
    prov = build_provenance({"audit": audit_kw, "factorial_protocol": proto}, repo_root=REPO_ROOT)

    records: list[dict[str, Any]] = []
    identity: dict[str, bool] = {}
    t_all = time.perf_counter()
    for seed in args.seeds:
        stored = fact["records"][str(seed)]["R-CONSTRUCT"]["audits"]
        genomes = regenerate_r_construct(base.cppn, seed, int(proto["n_hidden"]), int(proto["n_conns"]), int(proto["genomes_per_cell"]))
        for rank in range(int(args.genomes_per_seed)):
            path = out_dir / "audits" / f"r_construct_seed{seed}_g{rank}.json"
            if path.exists():
                if not args.resume:
                    raise SystemExit(f"{path} exists; pass --resume or choose another --output-dir")
                if not config_matches_ignoring_code(read_provenance(path), prov):
                    raise SystemExit(f"{path} was made with other settings; choose another --output-dir")
                audit = json.loads(path.read_text(encoding="utf-8"))
                print(f"[rconstruct-twins] reuse seed={seed} rank={rank}", flush=True)
            else:
                t0 = time.perf_counter()
                print(f"[rconstruct-twins] audit seed={seed} rank={rank} hidden={len(genomes[rank].hidden_ids())}", flush=True)
                audit = audit_genome_against_twins(
                    genomes[rank], renderer, dino,
                    twin_seed_base=int(seed) * 100 + rank, sweep_seed=1000 + int(seed), twin_dir=path.with_suffix(""), **audit_kw,
                )
                audit["wall_s"] = float(time.perf_counter() - t0)
                path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
                write_provenance(path, prov)
            ok = matches_factorial_audit(audit, stored[rank])
            identity[f"{seed}_g{rank}"] = ok
            if not ok:
                raise SystemExit(f"seed {seed} rank {rank}: regenerated genome does not match the factorial's audit")
            psnrs = [t["dense_twin_psnr"] for t in audit["twins"]]
            print(f"[rconstruct-twins] seed={seed} rank={rank} twin PSNR {['%.1f' % x for x in psnrs]}", flush=True)
            records.append({"seed": int(seed), "rank": rank, "audit": audit})

    ref_records = [r for r in sel["records"][REFERENCE_ARM] if int(r["seed"]) in set(args.seeds)]
    stats = aggregate_selector_ufr({REFERENCE_ARM: ref_records, ARM: records}, list(args.seeds), reference_arm=REFERENCE_ARM,
                                   r2_min=rule["r2_min"], psnr_min=rule["psnr_min_db"])
    summary = {
        "experiment": "rconstruct_twins",
        "design": "docs/prereg-selection-vs-growth-factorial_2026-12-15.md (secondary check: twins of R-CONSTRUCT)",
        "seeds": [int(s) for s in args.seeds],
        "genomes_per_seed": int(args.genomes_per_seed),
        "audit": audit_kw,
        "reference": {"arm": REFERENCE_ARM, "source": args.selector_summary},
        "identity_check": identity,
        "statistics": stats,
        "records": {ARM: records},
        "wall_time_s": float(time.perf_counter() - t_all),
    }
    out.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_provenance(out, prov)

    pa = stats["per_arm"]
    for arm in (REFERENCE_ARM, ARM):
        for m in ("novel_map_fraction", "num_novel_maps", "raw_active_hidden_sym_energy", "pca_active_hidden_sym_energy"):
            e = pa[arm].get(m, {}).get("evolved_vs_twin", {})
            if e.get("n", 0):
                print(f"[{arm}] {m}: evolved {e['mean_a']:.4f} vs twin {e['mean_b']:.4f}, a_wins {e['a_wins']}/{e['n']}, p={e['p_two_sided']:.4f}", flush=True)
        print(f"[{arm}] dense parity: {stats['parity']['per_arm'][arm]['dense']['num_included']}/{stats['parity']['per_arm'][arm]['dense']['num_genomes']}", flush=True)
    print(f"[rconstruct-twins] wrote {out} ({summary['wall_time_s'] / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

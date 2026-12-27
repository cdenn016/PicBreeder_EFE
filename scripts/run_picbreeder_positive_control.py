r"""Positive control for the Section 7 proxies on human-bred Picbreeder genomes.

The proxies of the representation section (novel-map fraction over structural and over live hidden
units, hidden symmetry energy, column-sweep metrics) were measured on genomes evolved by this
repository's selectors and on random sparse graphs, never on networks for which the property they
stand in for has been described. This script measures them on the three human-bred genomes released
with Kumar et al. (2025), the skull, the butterfly and the apple, imported losslessly by
``efe_picbreeder.cppn.picbreeder_import``, and on random graphs matched to each of them.

Cells, per Picbreeder genome with $N$ hidden nodes and $E$ connections after import:

``picbreeder``  the genome itself.
``r1``          ``random_sparse_dag`` at $(N, E)$, the generator of the selection-versus-growth
                factorial: activations uniform over the configured set, weights
                $\mathcal{N}(0, 1)$, biases $\mathcal{N}(0, 0.25)$.
``r2``          ``matched_marginal_random_genome``: the same wiring procedure, with the genome's own
                multiset of hidden activations, its output activations, its multiset of weights and
                zero biases, so that only the wiring differs from the Picbreeder genome.

Stage ``levels`` audits every genome without twins (``audit_genome_against_twins`` with
``num_twins=0``), drawing random graphs until ``--num-random`` per cell have a float32-determined
render; rejected draws are counted. Stage ``twins`` repeats the audit of the Picbreeder genomes with
three dense twins under the protocol of ``scripts/run_rconstruct_twins.py`` (6,000 Adam steps at
$3 \times 10^{-3}$, up to three restarts toward 40 dB, the same parity rule).

Both stages fine-tune each network once inside a mask and measure forgetting outside it. At the default
``--forget-lr`` of 3e-3, the rate of the stored run, this diverges on all three released networks (the error
inside the mask ends above its initial value), so that the stored drift is no forgetting.
``configs/reruns/picbreeder_positive_control_lr1e-4.yaml`` repeats the run at 1e-4 in a folder of its own.

Every unit is one JSON file under ``<output-dir>/units``; ``--resume`` reuses a unit whose stored
settings match, and no stored unit is replaced. The weights of the twins lie beside their unit in
``picbreeder_twins/``. The archives under ``--genome-dir`` are downloaded data: run this script with the
interpreter's isolated mode,
``python -I scripts/run_picbreeder_positive_control.py ...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable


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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import CPPNConfig, load_config
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker
from efe_picbreeder.cppn.picbreeder_import import (
    load_picbreeder_zip,
    matched_marginal_random_genome,
    picbreeder_graph_to_genome,
    reference_forward,
)
from efe_picbreeder.diagnostics.selection_growth_factorial import matched_num_conns, random_sparse_dag
from efe_picbreeder.diagnostics.selector_ufr import audit_genome_against_twins, parse_args_with_config
from efe_picbreeder.provenance import build_provenance, write_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG = "configs/picbreeder_exact_rff.yaml"
GENOMES: tuple[str, ...] = ("skull", "butterfly", "apple")
SOURCE = {
    "repository": "https://github.com/akarshkumar0101/fer",
    "commit": "67c270c197d8243435d6a9ad036e26c9c5e3712d",
    "license": "Apache-2.0",
    "paths": "picbreeder_genomes/{apple,butterfly,skull}.zip",
}
RNG_BASE = 20_261_220
LEVEL_AUDIT: dict[str, Any] = {
    "num_twins": 0, "render_size": 112, "num_sweeps": 16, "forget_steps": 150, "forget_lr": 3e-3,
    "include_sparse": False,
}
TWIN_AUDIT: dict[str, Any] = {
    "num_twins": 3, "render_size": 112, "num_sweeps": 16, "forget_steps": 150, "forget_lr": 3e-3,
    "dense_twin_steps": 6000, "dense_twin_lr": 3e-3, "dense_twin_target_psnr": 40.0,
    "dense_twin_max_restarts": 3, "include_sparse": False,
}
SWEEP_SEED = 1000


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _settings_key(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _render(genome: Genome, cppn_cfg: CPPNConfig, size: int) -> np.ndarray:
    """RGB image of ``genome`` at ``size`` pixels, shape ``(3, size, size)``, float64."""
    cfg = CPPNConfig(**{**cppn_cfg.__dict__, "render_size": int(size)})
    return CPPNRenderer(cfg, device="cpu").render_batch([genome])[0].double().numpy()


def _audit(genome: Genome, renderer: CPPNRenderer, encoder: Any, settings: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """One audit; a layerization failure is returned as a record with ``failed`` set."""
    t0 = time.perf_counter()
    try:
        out = audit_genome_against_twins(genome, renderer, encoder, sweep_seed=SWEEP_SEED, **settings, **extra)
    except AssertionError as exc:
        return {"failed": str(exc), "wall_s": float(time.perf_counter() - t0)}
    out["wall_s"] = float(time.perf_counter() - t0)
    return out


def stored_unit(path: Path, key: str, make: Callable[[], dict[str, Any]], resume: bool) -> dict[str, Any]:
    """The unit at ``path``, made and written if absent. A stored unit is returned under ``resume`` and never replaced."""
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("settings_key") != key:
            raise SystemExit(f"{path} was made under other settings; choose another --output-dir")
        if not resume:
            raise SystemExit(f"{path} exists; pass --resume or choose another --output-dir")
        return stored
    path.parent.mkdir(parents=True, exist_ok=True)
    record = make()
    record["settings_key"] = key
    path.write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--stage", choices=("levels", "twins"), default="levels")
    parser.add_argument("--genomes", type=str, nargs="+", default=list(GENOMES), choices=list(GENOMES))
    parser.add_argument("--genome-dir", type=str, default="data/external/kumar2025_fer_picbreeder_genomes")
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/picbreeder_positive_control")
    parser.add_argument("--num-random", type=int, default=60, help="Float32-determined random graphs per cell and genome.")
    parser.add_argument("--max-draws-factor", type=float, default=3.0, help="Stop a cell after this many times --num-random draws.")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--forget-lr", type=float, default=float(LEVEL_AUDIT["forget_lr"]),
                        help="Learning rate of the masked fine-tuning (stored run: 3e-3).")
    parser.add_argument("--resume", action="store_true")
    args = parse_args_with_config(parser)
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))

    def _path(s: str) -> Path:
        q = Path(s)
        return q if q.is_absolute() else REPO_ROOT / q

    genome_dir, out_dir = _path(args.genome_dir), _path(args.output_dir)
    (out_dir / "units").mkdir(parents=True, exist_ok=True)
    (out_dir / "renders").mkdir(parents=True, exist_ok=True)

    from PIL import Image

    from efe_picbreeder.encoder import DINOv2Encoder

    cppn_cfg = load_config(REPO_ROOT / BASE_CONFIG).cppn
    cppn_cfg.render_size = int(LEVEL_AUDIT["render_size"])
    renderer = CPPNRenderer(cppn_cfg, device="cpu")
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", pooling="cls", cpu_bf16=True)
    level_audit = {**LEVEL_AUDIT, "forget_lr": float(args.forget_lr)}
    twin_audit = {**TWIN_AUDIT, "forget_lr": float(args.forget_lr)}
    settings = {"level_audit": level_audit, "twin_audit": twin_audit, "sweep_seed": SWEEP_SEED, "rng_base": RNG_BASE,
                "cppn": {k: v for k, v in cppn_cfg.__dict__.items()}}
    prov = build_provenance(settings, repo_root=REPO_ROOT)

    def _unit(name: str, stem: str, key_settings: dict[str, Any], make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        return stored_unit(out_dir / "units" / name / f"{stem}.json", _settings_key(key_settings), make, bool(args.resume))

    import_report: dict[str, Any] = {"source": SOURCE, "genomes": {}}
    t_all = time.perf_counter()
    for name in args.genomes:
        gi = GENOMES.index(name)
        zip_path = genome_dir / f"{name}.zip"
        graph = load_picbreeder_zip(zip_path)
        genome, info = picbreeder_graph_to_genome(graph, cppn_cfg, genome_id=gi)
        fidelity = {}
        for size in (112, 256):
            rgb = _render(genome, cppn_cfg, size)  # (3, size, size)
            gap = np.abs(rgb - reference_forward(graph, render_size=size, radial_scale=cppn_cfg.radial_scale)["rgb"])
            fidelity[str(size)] = {"max_abs_diff": float(gap.max()), "mean_abs_diff": float(gap.mean())}
            if size == 256:
                Image.fromarray((np.clip(rgb, 0.0, 1.0).transpose(1, 2, 0) * 255.0).round().astype(np.uint8)).save(
                    out_dir / "renders" / f"{name}_256.png"
                )
        import_report["genomes"][name] = {"sha256": _sha256(zip_path), "import": info, "render_vs_reference": fidelity}
        n_hidden, n_conns = int(info["num_hidden"]), int(info["num_conns"])
        print(f"[{name}] N={n_hidden} E={n_conns} max |render - reference| at 112 px {fidelity['112']['max_abs_diff']:.2e}", flush=True)

        if args.stage == "twins":
            rec = _unit(name, "picbreeder_twins", {"audit": twin_audit, "genome": genome.to_dict()},
                        lambda: {"cell": "picbreeder", "audit": _audit(genome, renderer, encoder, twin_audit, twin_seed_base=100 * (gi + 1),
                                                                         twin_dir=out_dir / "units" / name / "picbreeder_twins")})
            a = rec["audit"]
            psnr = [round(float(t["dense_twin_psnr"]), 1) for t in a.get("twins", [])]
            print(f"[{name}] twins: PSNR {psnr}, dense parity {a.get('parity', {}).get('dense', {}).get('genome_ok')}, "
                  f"{a['wall_s'] / 60.0:.1f} min", flush=True)
            continue

        rec = _unit(name, "picbreeder_levels", {"audit": level_audit, "genome": genome.to_dict()},
                    lambda: {"cell": "picbreeder", "genome": genome.to_dict(), "audit": _audit(genome, renderer, encoder, level_audit)})
        ev = rec["audit"]["evolved"]
        print(f"[{name}] picbreeder: novel-map fraction {ev['novel_map_fraction']:.3f} (live {ev['novel_map_fraction_active']:.3f}), "
              f"PCA symmetry energy {ev['pca_active_hidden_sym_energy']:.3f}, final over initial in-mask error "
              f"{ev.get('dense_forget_in_mask_adaptation_ratio', float('nan')):.2f}", flush=True)

        tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
        rngs = {"r1": random.Random(RNG_BASE + 1000 * gi + 1), "r2": random.Random(RNG_BASE + 1000 * gi + 2)}

        def _draw(cell: str, index: int) -> Genome:
            if cell == "r1":
                return random_sparse_dag(cppn_cfg, tracker, rngs["r1"], num_hidden=n_hidden, num_conns=matched_num_conns(n_hidden, n_conns, cppn_cfg.num_outputs))
            return matched_marginal_random_genome(genome, cppn_cfg, rngs["r2"], genome_id=index)

        for cell in ("r1", "r2"):
            kept, draws, t_cell = 0, 0, time.perf_counter()
            max_draws = int(args.max_draws_factor * args.num_random)
            while kept < int(args.num_random) and draws < max_draws:
                g = _draw(cell, draws)  # drawn every time, so the RNG stream does not depend on --resume
                rec = _unit(name, f"{cell}_{draws:04d}", {"audit": level_audit, "genome": g.to_dict()},
                            lambda g=g, cell=cell, draws=draws: {"cell": cell, "draw": draws, "genome": g.to_dict(),
                                                                 "audit": _audit(g, renderer, encoder, level_audit)})
                draws += 1
                a = rec["audit"]
                if "failed" not in a and bool(a.get("layerize_fp32_determined", False)):
                    kept += 1
            print(f"[{name}] {cell}: {kept} determined graphs from {draws} draws, {(time.perf_counter() - t_cell) / 60.0:.1f} min", flush=True)

    report_path = out_dir / f"import_report_{args.stage}.json"
    import_report["settings"] = settings
    import_report["stage"] = args.stage
    import_report["num_random"] = int(args.num_random)
    import_report["wall_time_s"] = float(time.perf_counter() - t_all)
    report_path.write_text(json.dumps(import_report, indent=2, default=float), encoding="utf-8")
    write_provenance(report_path, prov)
    print(f"done: stage {args.stage} in {import_report['wall_time_s'] / 60.0:.1f} min -> {report_path}", flush=True)


if __name__ == "__main__":
    main()

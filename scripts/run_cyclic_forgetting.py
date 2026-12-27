r"""Single-weight sweeps and cyclic forgetting on evolved, human-bred and random CPPNs (hypothesis 13).

Hypothesis 13 of ``docs/peer-review_2026-12-20.md`` has two halves: evolved networks show
attribute-monotone weight sweeps that random graphs lack, and the manuscript's forgetting null does
not survive the protocol of Lehman and Stanley (2026), which trains only the connections of the
evolved network and takes its targets from weight sweeps. Both are measured on four groups.

``picbreeder``  the skull, butterfly and apple genomes released with Kumar et al. (2025).
``rewired``     ``matched_marginal_random_genome`` draws from each Picbreeder genome: the same hidden
                activations, weights and sizes with random wiring.
``evolved``     the ten hero genomes of the manuscript's twin table (one per seed).
``random``      ``random_sparse_dag`` at each hero's hidden-node and connection counts.

Stage ``sweeps`` screens every connection of every genome at $w_c \pm \delta$ for a localized
change (``cyclic_forgetting.screen_single_weight_sweeps``) and embeds the frames of up to
``--max-conns`` sweeps per genome with CLIP ViT-B/32 in float32. Stage ``forget`` takes, for each
selected genome, the admissible sweep with the largest change inside its rectangle and runs cyclic
fine-tuning (Appendix C of the source: Adam at $10^{-4}$ with a 25-iteration warm-up, at most 300
iterations per target, early stopping at a training loss of 0.003, unit-norm gradient, optimizer
state carried across targets, six gradations out and six back per cycle) on two treatments: the
genome's own graph with only its nonzero parameters trained, and a dense GELU network of eight hidden
layers of width 64 trained from scratch on the origin image for 10,000 iterations at $3 \times 10^{-3}$.

Differences from the source that the note reports: images are 112 pixels on a side, not 256; the
training rectangle comes from the mass quantiles of the change, not from a hand-drawn box; the sweep
is chosen by rule, not by eye; and the graph treatment trains the genome's own parameters, without
the identity carriers that a layerized network adds.

Outputs under ``--output-dir`` (default ``outputs/paper1/cyclic_forgetting``): ``units/sweeps/<group>/<name>.pt``,
``sweeps_index.json``, ``attribute_text.pt``, ``units/forget/<group>/<name>__<treatment>_s<seed>.json``
and ``forget_index.json``, each index with a provenance sidecar.

``--group human_bred`` (stage 2 of protocol 8 in ``docs/hypotheses_2026-12-21_protocols.md``) replaces the four
groups by networks that people bred, read from ``sample.json`` of ``scripts/run_human_bred_control.py``: in the order
of the sample the first 60 with at most 35 hidden nodes and a first-tier task, each with two rewirings (``rewired``)
and one neutral growth (``grown``) of its parts. The sweeps stage then only screens, without CLIP; the forget stage
needs ``--graph-only``, i.e., it trains no dense twin, and renders in the training loop only the rectangle, which is all
that the loss reads. It needs a folder of its own, since file names do not contain the number of cycles.
``--dry-run`` checks the inputs and prints the plan. ``scripts/analyze_human_bred_forgetting.py`` reads the result.

A link of weight zero is no candidate for a task in any group (``LIVE_TASK_TIERS``), since fine-tuning keeps it frozen.
The stored thirty-cycle run had no such condition and holds one task of this kind, that of the rewiring
``butterfly_r001``; ``--allow-zero-weight-tasks`` gives its rule. The condition changes the task of no other network of
that run, so that ``configs/reruns/cyclic_forgetting_live_tasks.yaml`` repeats this rewiring alone, in a folder of its own.
``scripts/analyze_cyclic_forgetting.py --replace-units`` reads such a partial run in place of the stored units.

Neither stage replaces units made with other settings, and units made with the same settings need ``--resume``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _early_arg(argv: list[str], flag: str, default: str) -> str:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


# The forget stage runs single-thread workers in a process pool; the sweeps stage is one process.
_STAGE = _early_arg(sys.argv, "--stage", "sweeps")
_THREADS = 1 if _STAGE == "forget" else int(_early_arg(sys.argv, "--num-threads", "8"))
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(_THREADS)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

torch.set_num_threads(_THREADS)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.config import CPPNConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import (  # noqa: E402
    load_picbreeder_zip,
    matched_marginal_random_genome,
    picbreeder_graph_to_genome,
)
from efe_picbreeder.diagnostics import cyclic_forgetting as cf  # noqa: E402
from efe_picbreeder.diagnostics.attribute_sweeps import ATTRIBUTE_PAIRS, PROMPT_TEMPLATE  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.selection_growth_factorial import matched_num_conns, random_sparse_dag  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import parse_args_with_config  # noqa: E402
from efe_picbreeder.diagnostics.twin_parity import (  # noqa: E402
    REGISTERED_PSNR_MIN,
    REGISTERED_R2_MIN,
    compute_image_psnr,
    compute_image_r2,
    twin_meets_parity,
)
from efe_picbreeder.diagnostics.weight_space import get_sorted_enabled_connections, sweep_single_weight  # noqa: E402
from efe_picbreeder.provenance import build_provenance, json_sha256, write_provenance  # noqa: E402

PICBREEDER_CONFIG = "configs/picbreeder_exact_rff.yaml"
PICBREEDER_DIR = "data/external/kumar2025_fer_picbreeder_genomes"
PICBREEDER: tuple[str, ...] = ("skull", "butterfly", "apple")
HERO_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067)
HERO_RUNS_DIR = "outputs/paper1/ufr_forgetting_10seed/runs"
CLIP_MODEL = "openai/clip-vit-base-patch32"
RNG_BASE = 20_261_221
MIN_RENDER_VARIANCE = 1e-3
VISIBLE_MSE = 1e-3

# Screening tiers for the fine-tuning task, tried in order; fixed before any fine-tuning was run.
TASK_TIERS: tuple[dict[str, float], ...] = (
    {"max_area": 0.25, "min_inside_mse": 0.02, "max_outside_mse": 0.002},
    {"max_area": 0.50, "min_inside_mse": 0.02, "max_outside_mse": 0.002},
)
# A link of weight zero stays frozen in fine-tuning, so that its sweep is a task that cannot be learned. A color network
# can hold such links at its hue and saturation outputs; rewirings and growths move them into the graph. The tiers
# without the condition are those of the stored thirty-cycle run (``--allow-zero-weight-tasks``).
LIVE_TASK_TIERS: tuple[dict[str, float], ...] = tuple({**t, "min_weight_abs": 1e-12} for t in TASK_TIERS)
BOX_KEYS = ("row_lo", "row_hi", "col_lo", "col_hi", "area_fraction", "inside_mse", "outside_mse",
            "inside_energy_fraction", "total_mse")

DEFAULT_OUTPUT = "outputs/paper1/cyclic_forgetting"
# Stage 2 of protocol 8: networks that people bred, with children made of their own parts.
HUMAN_BRED = "human_bred"
HUMAN_CHILDREN: tuple[tuple[str, str, str, int], ...] = (  # group, key in the sample, letter in the name, number
    ("rewired", "rewirings", "r", 2), ("grown", "growths", "g", 1))
NUM_NETWORKS, MAX_HIDDEN = 60, 35
HUMAN_PROTOCOL = {"render_size": 112, "num_gradations": 6, "delta": 1.0, "cycles": 10, "loss_render": "rectangle"}
MAX_PROCESSES = 8
# Seconds per graph run of ten cycles beside seven others: mean of the eight stored runs of the skull, the butterfly
# and their rewirings (15,600 iterations of 29 ms), and the same divided by 3.7, the gain of a rectangle of 0.16 of the
# picture on made-up graphs of 18 to 35 hidden nodes.
SECONDS_PER_RUN = {"full": 448.0, "rectangle": 121.0}


def _settings_key(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=float).encode("utf-8")).hexdigest()[:16]


def _cfg_dict(cfg: CPPNConfig) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


def _cfg_from_dict(raw: dict[str, Any]) -> CPPNConfig:
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    return CPPNConfig(**{k: v for k, v in raw.items() if k in valid})


def _genome_meta(genome: Genome) -> dict[str, int]:
    return {
        "num_hidden": len(genome.hidden_ids()),
        "num_conns": int(genome.num_enabled_conns),
        "max_depth": int(genome.max_depth),
    }


def _load_hero_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_kumar_alignment", REPO_ROOT / "scripts" / "run_kumar_alignment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._use_ufr_runs_dir(HERO_RUNS_DIR)
    return module


# ---------------------------------------------------------------------------
# Stage 1: sweeps
# ---------------------------------------------------------------------------


@torch.no_grad()
def sweep_unit(
    genome: Genome,
    cfg: CPPNConfig,
    group: str,
    name: str,
    settings: dict[str, Any],
    clip: Any | None,
) -> dict[str, Any]:
    """Screen every connection and, with ``clip``, embed the frames of a seeded sample of sweeps."""
    size = int(settings["render_size"])
    num_grad = int(settings["num_gradations"])
    delta = float(settings["delta"])
    renderer = CPPNRenderer(cfg, device="cpu")
    origin = renderer.render_batch([genome], render_size=size).float()  # (1, 3, H, W)
    records = cf.screen_single_weight_sweeps(genome, renderer, delta=delta, render_size=size,
                                             mass=float(settings["box_mass"]), pad=int(settings["box_pad"]))
    unit = {
        "group": group, "name": name, "cfg": _cfg_dict(cfg), "genome": genome.to_dict(), **_genome_meta(genome),
        "render_variance": float(origin.var().item()),
        "records": records,
    }
    if clip is None:
        return unit
    num_enabled = len(get_sorted_enabled_connections(genome))
    rng = random.Random(f"sweeps:{group}:{name}")
    sampled = sorted(rng.sample(range(num_enabled), min(num_enabled, int(settings["max_conns"]))))
    steps = [delta * j / num_grad for j in range(1, num_grad + 1)]
    deltas = steps + [-d for d in steps]  # G frames out, then G frames the other way
    frames = [sweep_single_weight(genome, ci, deltas, renderer, render_size=size).float() for ci in sampled]
    stack = torch.cat([origin] + frames, dim=0)  # (1 + 2 G n, 3, H, W)
    emb = torch.cat([clip.encode(stack[i : i + 256]).float().cpu() for i in range(0, stack.shape[0], 256)], dim=0)
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sweep_emb = emb[1:].reshape(len(sampled), 2, num_grad, -1).reshape(2 * len(sampled), num_grad, -1)  # (S, G, d)
    distal = torch.stack([f[[num_grad - 1, 2 * num_grad - 1]] for f in frames]).reshape(2 * len(sampled), 3, size, size)
    pixel_mse = ((distal - origin) ** 2).mean(dim=(1, 2, 3))  # (S,)
    return {
        **unit,
        "sweep_conn_idx": [ci for ci in sampled for _ in (0, 1)],
        "sweep_sign": [s for _ in sampled for s in (1, -1)],
        "origin_embedding": emb[0].clone(),
        "sweep_embeddings": sweep_emb.clone(),
        "sweep_pixel_mse": pixel_mse.clone(),
    }


def _nonconstant(genome: Genome, cfg: CPPNConfig, size: int) -> bool:
    img = CPPNRenderer(cfg, device="cpu").render_batch([genome], render_size=size)
    return bool(torch.isfinite(img).all()) and float(img.var().item()) >= MIN_RENDER_VARIANCE


def sweep_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Settings of the sweeps stage for the four stored groups."""
    return {
        "render_size": int(args.render_size), "num_gradations": int(args.num_gradations), "delta": float(args.delta),
        "max_conns": int(args.max_conns), "box_mass": 0.95, "box_pad": 1, "clip_model": CLIP_MODEL,
        "clip_precision": "float32", "num_rewired": int(args.num_rewired), "num_random": int(args.num_random),
        "rng_base": RNG_BASE, "min_render_variance": MIN_RENDER_VARIANCE,
        "hero_seeds": list(args.hero_seeds), "picbreeder": list(args.picbreeder),
    }


def stage_sweeps(args: argparse.Namespace, out_dir: Path) -> None:
    from efe_picbreeder.encoder import CLIPEncoder
    from efe_picbreeder.observer.semantic_efe import CLIPTextEncoderCache

    settings = sweep_settings(args)
    key = _settings_key(settings)
    prov = build_provenance(settings, repo_root=REPO_ROOT)
    clip = CLIPEncoder(model_name=CLIP_MODEL, device="cpu", cpu_bf16=False)
    size = int(args.render_size)

    text = CLIPTextEncoderCache(model_name=CLIP_MODEL)
    pos = text.encode_texts([PROMPT_TEMPLATE.format(a[1]) for a in ATTRIBUTE_PAIRS])
    neg = text.encode_texts([PROMPT_TEMPLATE.format(a[2]) for a in ATTRIBUTE_PAIRS])
    torch.save({"names": [a[0] for a in ATTRIBUTE_PAIRS], "pos": pos, "neg": neg, "template": PROMPT_TEMPLATE,
                "clip_model": CLIP_MODEL}, out_dir / "attribute_text.pt")
    del text

    index: list[dict[str, Any]] = []
    draws: dict[str, dict[str, int]] = {}

    def _run(genome: Genome, cfg: CPPNConfig, group: str, name: str, parent: str | None, draw: int | None) -> None:
        path = out_dir / "units" / "sweeps" / group / f"{name}.pt"
        entry = {"group": group, "name": name, "parent": parent, "draw": draw,
                 "path": str(path.relative_to(out_dir)).replace("\\", "/"), **_genome_meta(genome)}
        if args.resume and path.exists():
            stored = torch.load(path, map_location="cpu", weights_only=True)
            if stored.get("settings_key") == key:
                index.append(entry)
                return
        t0 = time.perf_counter()
        unit = sweep_unit(genome, cfg, group, name, settings, clip)
        unit["settings_key"] = key
        unit["parent"] = parent
        unit["draw"] = draw
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(unit, path)
        index.append(entry)
        print(f"[{group}/{name}] N={entry['num_hidden']} E={entry['num_conns']} sweeps {len(unit['sweep_sign'])} "
              f"in {time.perf_counter() - t0:.1f}s", flush=True)

    t_all = time.perf_counter()
    pb_cfg = load_config(REPO_ROOT / PICBREEDER_CONFIG).cppn
    pb_cfg.render_size = size
    for gi_name in args.picbreeder:
        gi = PICBREEDER.index(gi_name)
        graph = load_picbreeder_zip(REPO_ROOT / PICBREEDER_DIR / f"{gi_name}.zip")
        genome, _ = picbreeder_graph_to_genome(graph, pb_cfg, genome_id=gi)
        _run(genome, pb_cfg, "picbreeder", gi_name, None, None)
        rng = random.Random(RNG_BASE + 1000 * gi + 2)
        kept, drawn = 0, 0
        while kept < int(args.num_rewired) and drawn < 20 * int(args.num_rewired):
            g = matched_marginal_random_genome(genome, pb_cfg, rng, genome_id=drawn)  # drawn every time
            drawn += 1
            if not _nonconstant(g, pb_cfg, size):
                continue
            _run(g, pb_cfg, "rewired", f"{gi_name}_r{kept:03d}", gi_name, drawn - 1)
            kept += 1
        draws[f"rewired/{gi_name}"] = {"kept": kept, "drawn": drawn}

    hero_mod = _load_hero_module() if args.hero_seeds else None
    for hi, seed in enumerate(args.hero_seeds):
        genome, renderer, _meta = hero_mod.load_hero_checkpoint(int(seed), torch.device("cpu"))
        cfg = renderer.cfg
        cfg.render_size = size
        hero_name = f"hero{int(seed)}"
        _run(genome, cfg, "evolved", hero_name, None, None)
        tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
        rng = random.Random(RNG_BASE + 1000 * hi + 1)
        n_hidden, n_conns = len(genome.hidden_ids()), int(genome.num_enabled_conns)
        kept, drawn = 0, 0
        while kept < int(args.num_random) and drawn < 20 * int(args.num_random):
            g = random_sparse_dag(cfg, tracker, rng, num_hidden=n_hidden, num_conns=matched_num_conns(n_hidden, n_conns, cfg.num_outputs))
            drawn += 1
            if not _nonconstant(g, cfg, size):
                continue
            _run(g, cfg, "random", f"{hero_name}_r{kept:03d}", hero_name, drawn - 1)
            kept += 1
        draws[f"random/{hero_name}"] = {"kept": kept, "drawn": drawn}

    report = {"settings": settings, "settings_key": key, "units": index, "draws": draws,
              "wall_time_s": float(time.perf_counter() - t_all)}
    index_path = out_dir / "sweeps_index.json"
    index_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    write_provenance(index_path, prov)
    print(f"done: {len(index)} genomes in {report['wall_time_s'] / 60.0:.1f} min -> {index_path}", flush=True)


# ---------------------------------------------------------------------------
# The group human_bred: sample, folder, screening
# ---------------------------------------------------------------------------


def read_sample(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Networks of ``sample.json`` in its order, and what is wrong with the file.

    A rewiring or growth that the sample lacks, because every draw was constant, counts later like one without a task.
    """
    if not path.exists():
        return [], [f"the sample {path} is absent; run scripts/run_human_bred_control.py --stage sample first"]
    networks = json.loads(path.read_text(encoding="utf-8"))["networks"]
    problems = []
    if len({n["id"] for n in networks}) != len(networks):
        problems.append("a network occurs twice in the sample")
    for n in networks:
        hidden = len(Genome.from_dict(n["genome"]).hidden_ids())
        if hidden != int(n["num_hidden"]):
            problems.append(f"{n['id']}: num_hidden is {n['num_hidden']}, its genome has {hidden}")
    return networks, problems


def human_sweep_settings(args: argparse.Namespace, networks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "group": HUMAN_BRED, "render_size": int(args.render_size), "num_gradations": int(args.num_gradations),
        "delta": float(args.delta), "box_mass": 0.95, "box_pad": 1, "task_tiers": [dict(t) for t in LIVE_TASK_TIERS],
        "num_networks": NUM_NETWORKS, "max_hidden": MAX_HIDDEN, **{key: count for _, key, _, count in HUMAN_CHILDREN},
        "cppn": _cfg_dict(load_config(REPO_ROOT / PICBREEDER_CONFIG).cppn), "sample_sha256": json_sha256(networks),
    }


def option_problems(args: argparse.Namespace, out_dir: Path) -> list[str]:
    """Options that do not go together; both new kinds of run are kept out of the default folder."""
    default = out_dir == (REPO_ROOT / DEFAULT_OUTPUT).resolve()
    problems = [f"{out_dir} is the default folder, which is kept for the thirty-cycle run of the four groups with --allow-zero-weight-tasks; "
                "pass that option or another --output-dir"] if default else []
    if args.group is None:
        misplaced = [f"{flag} belongs to --group {HUMAN_BRED}" for flag, on in (("--dry-run", args.dry_run), ("--full-picture", args.full_picture),
                                                                              ("--no-clip", args.no_clip)) if on]
        return misplaced + (problems if args.stage == "forget" and (args.graph_only or not args.allow_zero_weight_tasks) else [])
    problems += [f"{flag} above {MAX_PROCESSES} is not allowed on this machine"
                for flag, n in (("--workers", args.workers), ("--num-threads", args.num_threads)) if int(n) > MAX_PROCESSES]
    if args.rectangle_loss:
        problems.append(f"--rectangle-loss belongs to the stored groups; --group {HUMAN_BRED} uses the rectangle unless --full-picture is given")
    if args.stage == "forget":
        wanted = HUMAN_CHILDREN[0][3]
        if not args.graph_only:
            problems.append(f"--group {HUMAN_BRED} is run without twins; pass --graph-only")
        if args.allow_zero_weight_tasks:
            problems.append("--allow-zero-weight-tasks belongs to the stored groups")
        if int(args.rewired_per_genome) != wanted:
            problems.append(f"--group {HUMAN_BRED} has {wanted} rewirings per network; pass --rewired-per-genome {wanted}")
    return problems


def _groups_in(out_dir: Path) -> set[str]:
    return {p.name for part in ("sweeps", "forget") for p in (out_dir / "units" / part).glob("*") if p.is_dir()}


def folder_problem(args: argparse.Namespace, out_dir: Path, key: str) -> str | None:
    """Reason not to write the units of this stage into ``out_dir``, or ``None``.

    The unit files are read, since an interrupted run leaves no index.
    """
    groups = _groups_in(out_dir)
    if args.group is None and HUMAN_BRED in groups:
        return f"{out_dir} holds units of another group ({HUMAN_BRED})"
    if args.group == HUMAN_BRED and (foreign := groups - {HUMAN_BRED, *(c[0] for c in HUMAN_CHILDREN)}):
        return f"{out_dir} holds units of another group ({', '.join(sorted(foreign))})"
    if args.stage == "sweeps":
        found = {torch.load(p, map_location="cpu", weights_only=True).get("settings_key") for p in (out_dir / "units" / "sweeps").rglob("*.pt")}
    else:
        found = {json.loads(p.read_text(encoding="utf-8")).get("settings_key") for p in (out_dir / "units" / "forget").rglob("*.json")}
    index = out_dir / f"{args.stage}_index.json"
    if index.exists():
        found.add(json.loads(index.read_text(encoding="utf-8")).get("settings_key"))
    if found - {key}:
        return f"{out_dir} holds {args.stage} units made with other settings (number of cycles, sample or another option)"
    if found and not args.resume:
        return f"{out_dir} holds finished {args.stage} units; pass --resume or choose another folder"
    return None


def _print_plan(lines: list[str], settings: dict[str, Any], problems: list[str]) -> None:
    departs = [f"{k} {settings[k]}" for k, v in HUMAN_PROTOCOL.items() if k in settings and settings[k] != v]
    for text in [*lines, *(["NOT THE PROTOCOL: " + ", ".join(departs)] if departs else []), *(f"problem: {t}" for t in problems)]:
        print(f"  {text}")
    print(f"READY: {f'no, {len(problems)} problems' if problems else 'yes'}", flush=True)


def stage_sweeps_human_bred(args: argparse.Namespace, out_dir: Path) -> None:
    """Screen networks in the order of the sample until ``NUM_NETWORKS`` have a first-tier task, and the children of those."""
    sample = (REPO_ROOT / args.sample).resolve()
    networks, problems = read_sample(sample)
    within = [n for n in networks if int(n["num_hidden"]) <= MAX_HIDDEN]
    settings = human_sweep_settings(args, networks)
    key = _settings_key(settings)
    folder = folder_problem(args, out_dir, key)
    problems += [folder] if folder else []
    if args.dry_run:
        _print_plan([f"sample {sample}: {len(networks)} networks, {len(within)} with at most {MAX_HIDDEN} hidden nodes",
                     f"wanted: the first {NUM_NETWORKS} with a first-tier task, each with 2 rewirings and 1 growth",
                     f"screening only, {args.num_threads} threads, no CLIP; output folder {out_dir}"], settings, problems)
        return
    if problems:
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))
    prov = build_provenance(settings, repo_root=REPO_ROOT)
    cfg = load_config(REPO_ROOT / PICBREEDER_CONFIG).cppn
    cfg.render_size = int(args.render_size)
    index: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    def _screen(group: str, name: str, parent: str | None, raw: dict[str, Any]) -> tuple[dict[str, Any], int | None]:
        """Index entry of a network and the tier of its task; a unit on disk was made with these settings."""
        genome = Genome.from_dict(raw)
        path = out_dir / "units" / "sweeps" / group / f"{name}.pt"
        if path.exists():
            unit = torch.load(path, map_location="cpu", weights_only=True)
        else:
            unit = {**sweep_unit(genome, cfg, group, name, settings, None), "settings_key": key, "parent": parent, "draw": None}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            torch.save(unit, tmp)
            os.replace(tmp, path)
        entry = {"group": group, "name": name, "parent": parent, "draw": None,
                 "path": str(path.relative_to(out_dir)).replace("\\", "/"), **_genome_meta(genome)}
        return entry, select_task(unit["records"], LIVE_TASK_TIERS)[1]

    screened = used = 0
    for net in within:
        if used == NUM_NETWORKS:
            break
        screened += 1
        entry, tier = _screen(HUMAN_BRED, net["id"], None, net["genome"])
        if tier != 1:
            skipped.append({"name": net["id"], "tier": tier})
            continue
        used += 1
        index.append({**entry, "root": net["root"]})
        for group, sample_key, letter, count in HUMAN_CHILDREN:
            index += [_screen(group, f"{net['id']}_{letter}{k}", net["id"], raw)[0] for k, raw in enumerate(net[sample_key][:count])]
        print(f"[{used}/{NUM_NETWORKS}] {net['id']} N={entry['num_hidden']} E={entry['num_conns']} "
              f"({(time.perf_counter() - t_all) / 60.0:.1f} min)", flush=True)
    counts = {"in_sample": len(networks), "within_size": len(within), "screened": screened, "used": used,
              "roots": len({u["root"] for u in index if u["group"] == HUMAN_BRED})}
    index_path = out_dir / "sweeps_index.json"
    write_json_atomic(index_path, {"settings": settings, "settings_key": key, "units": index, "skipped": skipped, "counts": counts,
                                   "wall_time_s": float(time.perf_counter() - t_all)})
    write_provenance(index_path, prov)
    print(f"done: {used} of {NUM_NETWORKS} networks with a first-tier task among {screened} screened "
          f"({sum(s['tier'] == 2 for s in skipped)} skipped with a second-tier task, {sum(s['tier'] is None for s in skipped)} without a task) -> {index_path}"
          + ("" if used == NUM_NETWORKS else "; all that qualify are used"), flush=True)


# ---------------------------------------------------------------------------
# Stage 2: cyclic forgetting
# ---------------------------------------------------------------------------


def select_task(records: list[dict[str, Any]], tiers: tuple[dict[str, float], ...] = TASK_TIERS) -> tuple[dict[str, Any] | None, int | None]:
    """The fine-tuning task of a genome and the screening tier that admitted it."""
    for tier, thresholds in enumerate(tiers, start=1):
        task = cf.select_sweep_task(records, **thresholds)
        if task is not None:
            return task, tier
    return None, None


_CLIP: Any = None


def _worker_init() -> None:
    torch.set_num_threads(1)


def forget_unit(payload: dict[str, Any]) -> dict[str, Any]:
    """One cyclic fine-tuning run (a process-pool worker; one thread)."""
    global _CLIP
    torch.set_num_threads(1)
    from efe_picbreeder.encoder import CLIPEncoder

    s = payload["settings"]
    if _CLIP is None and not s.get("no_clip"):
        _CLIP = CLIPEncoder(model_name=CLIP_MODEL, device="cpu", cpu_bf16=False)
    size = int(s["render_size"])
    cfg = _cfg_from_dict(payload["cfg"])
    cfg.render_size = size
    renderer = CPPNRenderer(cfg, device="cpu")
    genome = Genome.from_dict(payload["genome"])
    task = payload["task"]
    frames = cf.single_weight_frames(genome, int(task["conn_idx"]), float(task["delta"]), int(s["num_gradations"]),
                                     renderer, render_size=size).float()  # (G + 1, 3, H, W)
    box = cf.ChangeBox(**{k: task[k] for k in BOX_KEYS})
    mask = box.mask(size, size)
    t0 = time.perf_counter()
    twin_info: dict[str, Any] | None = None
    if payload["treatment"] == "graph":
        model: torch.nn.Module = cf.SparseGraphModel(genome, renderer)
    else:
        model, twin_info = cf.train_gelu_twin(frames[0:1], renderer, steps=int(s["twin_steps"]), lr=float(s["twin_lr"]),
                                              seed=int(payload["twin_seed"]), render_size=size)
        with torch.no_grad():
            pred = model(render_size=size)
        twin_info["r2"] = float(compute_image_r2(pred, frames[0:1]))
        twin_info["psnr"] = float(compute_image_psnr(pred, frames[0:1]))
        # The registered analysis uses the rule it was registered with, not the later fit floor.
        twin_info["parity"] = bool(twin_meets_parity(twin_info["r2"], twin_info["psnr"],
                                                     r2_min=REGISTERED_R2_MIN, psnr_min=REGISTERED_PSNR_MIN))
        twin_info["train_wall_s"] = float(time.perf_counter() - t0)
    t1 = time.perf_counter()
    report = cf.run_cyclic_finetuning(
        model, frames, mask, cycles=int(s["cycles"]), lr=float(s["lr"]), warmup_iters=int(s["warmup_iters"]),
        max_iters=int(s["max_iters"]), loss_threshold=float(s["loss_threshold"]),
        embed=None if s.get("no_clip") else (lambda x: _CLIP.encode(x).float()), render_size=size, rectangle_only=s.get("loss_render") == "rectangle",
    )
    with torch.no_grad():
        final = model(render_size=size)[0].clamp(0.0, 1.0)
    out = {
        "group": payload["group"], "name": payload["name"], "parent": payload["parent"],
        "treatment": payload["treatment"], "twin_seed": payload["twin_seed"], "task": task, "tier": payload["tier"],
        "twin": twin_info, "report": report.to_dict(), "finetune_wall_s": float(time.perf_counter() - t1),
        "wall_s": float(time.perf_counter() - t0), "settings_key": payload["settings_key"],
    }
    path = Path(payload["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"origin": (frames[0] * 255.0).round().to(torch.uint8), "distal": (frames[-1] * 255.0).round().to(torch.uint8),
                "final": (final * 255.0).round().to(torch.uint8), "box": [box.row_lo, box.row_hi, box.col_lo, box.col_hi]},
               path.with_suffix(".pt"))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)
    return out


def task_tiers(args: argparse.Namespace) -> tuple[dict[str, float], ...]:
    """The screening tiers of a run: those of the stored run only on request."""
    return TASK_TIERS if args.allow_zero_weight_tasks else LIVE_TASK_TIERS


def forget_settings(args: argparse.Namespace, sweeps_index: dict[str, Any]) -> dict[str, Any]:
    """Settings of the forget stage; with ``--allow-zero-weight-tasks`` alone they are those of the stored run, key by key."""
    sweep_settings = sweeps_index["settings"]
    settings = {
        "render_size": int(sweep_settings["render_size"]), "num_gradations": int(sweep_settings["num_gradations"]),
        "delta": float(sweep_settings["delta"]), "cycles": int(args.cycles), "lr": 1e-4, "warmup_iters": 25,
        "max_iters": 300, "loss_threshold": 3e-3, "twin_steps": int(args.twin_steps), "twin_lr": 3e-3,
        "twin_layers": 8, "twin_width": 64, "task_tiers": [dict(t) for t in task_tiers(args)],
        "rewired_per_genome": int(args.rewired_per_genome), "random_per_hero": 1,
        "picbreeder_twin_seeds": int(args.picbreeder_twin_seeds), "sweeps_settings_key": sweeps_index["settings_key"],
    }
    if args.graph_only:
        settings["graph_only"] = True
    if args.group is not None:
        settings.update({"group": args.group, "loss_render": "full" if args.full_picture else "rectangle"})
    elif args.rectangle_loss:
        settings["loss_render"] = "rectangle"
    if args.no_clip:
        settings["no_clip"] = True
    return settings


def stage_forget(args: argparse.Namespace, out_dir: Path) -> None:
    index_file = out_dir / "sweeps_index.json"
    if args.group is not None and not index_file.exists():
        if args.dry_run:
            return _print_plan([], {}, [f"{index_file} is absent; run --stage sweeps --group {args.group} first"])
        raise SystemExit(f"{index_file} is absent; run --stage sweeps --group {args.group} first")
    sweeps_index = json.loads(index_file.read_text(encoding="utf-8"))
    settings = forget_settings(args, sweeps_index)
    key = _settings_key(settings)
    folder = folder_problem(args, out_dir, key)
    if folder and not args.dry_run:
        raise SystemExit(folder)
    prov = build_provenance(settings, repo_root=REPO_ROOT)

    tiers = task_tiers(args)
    units = {(u["group"], u["name"]): u for u in sweeps_index["units"]}
    loaded: dict[tuple[str, str], dict[str, Any]] = {}

    def _unit(group: str, name: str) -> dict[str, Any]:
        if (group, name) not in loaded:
            loaded[(group, name)] = torch.load(out_dir / units[(group, name)]["path"], map_location="cpu", weights_only=True)
        return loaded[(group, name)]

    selected: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    def _take(group: str, name: str) -> bool:
        unit = _unit(group, name)
        task, tier = select_task(unit["records"], tiers)
        if task is None:
            excluded.append({"group": group, "name": name, "reason": "no admissible sweep"})
            return False
        selected.append({"group": group, "name": name, "parent": units[(group, name)]["parent"], "task": task, "tier": tier,
                         "cfg": unit["cfg"], "genome": unit["genome"]})
        return True

    def _take_children(group: str, parent: str, count: int) -> None:
        children = sorted((u for u in sweeps_index["units"] if u["group"] == group and u["parent"] == parent), key=lambda u: u["name"])
        tier_of = {c["name"]: select_task(_unit(group, c["name"])["records"], tiers)[1] for c in children}
        order = [c["name"] for c in children if tier_of[c["name"]] == 1] + [c["name"] for c in children if tier_of[c["name"]] == 2]
        for child in order[:count]:
            _take(group, child)
        if len(order) < count:
            excluded.append({"group": group, "name": f"{parent} (children)", "reason": f"{len(order)} of {count} with an admissible sweep"})

    for u in sweeps_index["units"]:
        if u["group"] == "picbreeder":
            _take("picbreeder", u["name"])
            _take_children("rewired", u["name"], int(args.rewired_per_genome))
        elif u["group"] == "evolved":
            _take("evolved", u["name"])
            _take_children("random", u["name"], 1)
        elif u["group"] == HUMAN_BRED:
            _take(HUMAN_BRED, u["name"])
            _take_children("rewired", u["name"], int(args.rewired_per_genome))
            _take_children("grown", u["name"], 1)

    payloads: list[dict[str, Any]] = []
    for gi, sel in enumerate(selected):
        seeds = range(int(args.picbreeder_twin_seeds)) if sel["group"] == "picbreeder" else range(1)
        jobs = [("graph", None)] + ([] if args.graph_only else [("sgd", 1000 * gi + s) for s in seeds])
        for treatment, twin_seed in jobs:
            stem = f"{sel['name']}__{treatment}" + ("" if twin_seed is None else f"_s{twin_seed}")
            path = out_dir / "units" / "forget" / sel["group"] / f"{stem}.json"
            payloads.append({**sel, "treatment": treatment, "twin_seed": twin_seed, "settings": settings,
                             "settings_key": key, "path": str(path)})
    if args.only:
        payloads = [p for p in payloads if p["name"] in args.only]
    if args.limit:
        payloads = payloads[: int(args.limit)]

    pending = []
    for p in payloads:
        path = Path(p["path"])
        if args.resume and path.exists() and json.loads(path.read_text(encoding="utf-8")).get("settings_key") == key:
            continue
        pending.append(p)
    # Deep graphs and dense twins take longest, so they start first.
    pending.sort(key=lambda p: (-(p["treatment"] == "sgd"), -len(p["genome"].get("connections", []))))
    if args.dry_run:
        hours = len(pending) * SECONDS_PER_RUN[settings["loss_render"]] * int(args.cycles) / HUMAN_PROTOCOL["cycles"] / int(args.workers) / 3600.0
        return _print_plan([f"{len(payloads)} runs of {args.cycles} cycles, {len(pending)} to do, {len(excluded)} exclusions; {args.workers} single-thread workers",
                            f"about {hours:.1f} h, if the other work on the machine leaves the workers their cores; output folder {out_dir}"],
                           settings, [folder] if folder else [])
    print(f"{len(selected)} genomes with a task, {len(excluded)} exclusions, {len(payloads)} runs, {len(pending)} to do "
          f"on {args.workers} single-thread workers", flush=True)

    t_all = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=int(args.workers), initializer=_worker_init) as pool:
        futures = {pool.submit(forget_unit, p): p for p in pending}
        for fut in as_completed(futures):
            p = futures[fut]
            out = fut.result()
            done += 1
            rep = out["report"]
            twin = "" if out["twin"] is None else f" twin {out['twin']['psnr']:.1f} dB"
            print(f"[{done}/{len(pending)}] {p['group']}/{p['name']} {p['treatment']}{twin}: mean held-out MSE "
                  f"{rep['mean_val_mse']:.5f}, threshold rate {rep['threshold_rate']:.2f}, {rep['iterations_total']} its, "
                  f"{out['wall_s'] / 60.0:.1f} min (elapsed {(time.perf_counter() - t_all) / 60.0:.1f})", flush=True)

    index = {
        "settings": settings, "settings_key": key,
        "selected": [{k: v for k, v in sel.items() if k not in ("genome", "cfg")} for sel in selected],
        "excluded": excluded,
        "runs": [{"group": p["group"], "name": p["name"], "parent": p["parent"], "treatment": p["treatment"],
                  "twin_seed": p["twin_seed"], "path": str(Path(p["path"]).relative_to(out_dir)).replace("\\", "/")} for p in payloads],
        "wall_time_s": float(time.perf_counter() - t_all),
    }
    index_path = out_dir / ("forget_index_partial.json" if args.limit or args.only else "forget_index.json")
    index_path.write_text(json.dumps(index, indent=2, default=float), encoding="utf-8")
    write_provenance(index_path, prov)
    print(f"done: {len(pending)} runs in {index['wall_time_s'] / 60.0:.1f} min -> {index_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", choices=("sweeps", "forget"), default="sweeps")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-threads", type=int, default=8, help="Threads of the sweeps stage.")
    parser.add_argument("--workers", type=int, default=8, help="Single-thread workers of the forget stage.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--num-gradations", type=int, default=6)
    parser.add_argument("--delta", type=float, default=1.0)
    parser.add_argument("--max-conns", type=int, default=32)
    parser.add_argument("--num-rewired", type=int, default=30)
    parser.add_argument("--num-random", type=int, default=5)
    parser.add_argument("--hero-seeds", type=int, nargs="*", default=list(HERO_SEEDS))
    parser.add_argument("--picbreeder", type=str, nargs="*", default=list(PICBREEDER))
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--twin-steps", type=int, default=10_000)
    parser.add_argument("--rewired-per-genome", type=int, default=3)
    parser.add_argument("--picbreeder-twin-seeds", type=int, default=3)
    parser.add_argument("--group", choices=(HUMAN_BRED,), default=None, help="Run networks that people bred in place of the four stored groups.")
    parser.add_argument("--sample", type=str, default="outputs/paper1/human_bred_control/sample.json", help="Networks of --group human_bred.")
    parser.add_argument("--graph-only", action="store_true", help="Train no dense twin.")
    parser.add_argument("--allow-zero-weight-tasks", action="store_true",
                        help="Rule of the stored thirty-cycle run: a task may sweep a link of weight zero, which fine-tuning keeps frozen.")
    parser.add_argument("--full-picture", action="store_true", help="With --group: render the full picture in the training loop.")
    parser.add_argument("--rectangle-loss", action="store_true",
                        help="Stored groups: render only the rectangle in the training loop, as --group does. Rounding differs from the stored run.")
    parser.add_argument("--no-clip", action="store_true",
                        help="With --group: record no CLIP distance, which analyze_human_bred_forgetting.py does not read, and load no encoder.")
    parser.add_argument("--dry-run", action="store_true", help="With --group: check the inputs and print the plan; write nothing.")
    parser.add_argument("--only", type=str, nargs="*", default=[], help="Run only the networks of these names; seeds and file names are those of the full run.")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first runs (smoke test).")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser(), argv)
    out_dir = (REPO_ROOT / args.output_dir).resolve()
    if problems := option_problems(args, out_dir):
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))
    if args.group is None:
        if args.stage == "sweeps" and (problem := folder_problem(args, out_dir, _settings_key(sweep_settings(args)))):
            raise SystemExit(problem)
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "sweeps" and args.group == HUMAN_BRED:
        stage_sweeps_human_bred(args, out_dir)
    elif args.stage == "sweeps":
        stage_sweeps(args, out_dir)
    else:
        stage_forget(args, out_dir)


if __name__ == "__main__":
    main()

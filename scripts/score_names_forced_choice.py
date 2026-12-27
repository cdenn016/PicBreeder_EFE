r"""Forced choice among the 64 names on niche leaders and on pictures nobody selected (Paper 1, protocol 1).

Specification: section 1 of ``docs/hypotheses_2026-12-21_protocols.md``. CLIP ViT-B/32 filed every archive picture
under a name. The held-out critic (:mod:`efe_picbreeder.diagnostics.heldout_critic`, CLIP ViT-B/16) gives the margin of
all 64 names for the same picture, and the outcome of a run is the share of its pictures whose filed name comes first.
The term with the negatives is common to all names, so this rank is the rank of the positive term alone.

Pictures: the leaders of the stored Cascading, flat and matched-injection archives; for every Cascading leader three
winners of the random-parent run of the same seed with as many hidden nodes (:func:`match_by_size`), filed by the rule
of the archive (:func:`file_pictures`); the three released Picbreeder networks and their 180 stored rewirings.

Primary test, ten Cascading runs against ten random-parent runs: exact two-sided permutation test for the difference of
the mean shares and a Welch 95% interval, which decides. Refuted if its upper limit is below 0.10, else supported if its
lower limit is above zero, else undecided. A second interval resamples runs and names together and decides nothing: it is a percentile bootstrap, which with few
runs covers less than its nominal level.
By-product: archive spacing of RFF-BLR over that of random parents among 1,500 distinct winners, copies barred in both.

Every arm and seed is one JSON file under ``<output-dir>/units``. ``--resume`` reuses the units whose fingerprint
(settings and hashes of the inputs) matches. ``--dry-run`` checks the inputs and prints the plan without loading a model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence


def _early_threads(argv: list[str], default: int = 4) -> int:
    """Read ``--num-threads`` before NumPy and PyTorch are imported so BLAS and OpenMP honor it."""
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(_early_threads(sys.argv[1:]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from score_cascading_heldout import ARMS, DEFAULT_HELDOUT_MODEL, archive_from_checkpoint, final_checkpoint  # noqa: E402

from efe_picbreeder.config import CPPNConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.heldout_critic import (  # noqa: E402
    HELDOUT_NEGATIVE_PROMPTS,
    HELDOUT_POSITIVE_TEMPLATES,
    HeldOutDetailCritic,
)
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint  # noqa: E402
from efe_picbreeder.encoder import CLIPEncoder  # noqa: E402
from efe_picbreeder.encoder.base import BaseEncoder  # noqa: E402
from efe_picbreeder.observer.semantic_efe import (  # noqa: E402
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticEfeObserver,
)
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import exact_sign_flip_test, paired_t_interval, two_sample_comparison  # noqa: E402

EXPERIMENT = "names_forced_choice"
SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067)
NAMES: tuple[str, ...] = CONCRETE_CONCEPT_LABELS_64
# Near names to be merged, fixed before the run from the list of the 64 names.
NEAR_NAMES: tuple[tuple[str, ...], ...] = (
    ("butterfly", "moth"),
    ("human face", "alien face", "cat face", "fox face", "wolf face", "lion face", "robot face"),
)
RELEASED: tuple[str, ...] = ("skull", "butterfly", "apple")
TREATMENT, NULL = "cascading_efe", "random_parents"
NULL_ARM, RFF_ARM, REFERENCE_RUN = "uniform_random_barred", "rff_blr_clones_barred", "rff_blr_reference_seed42"
PICBREEDER_CONFIG = "configs/picbreeder_exact_rff.yaml"
BUDGET = {"generations": 200, "pop_size": 48, "num_parents": 12}
RENDER_SIZE, BATCH_SIZE = 112, 32
VIEWS, VIEW_SEED = 4, 8819
NUM_WINNERS = 1500  # distinct winners per run in the spacing by-product
PER_LEADER, REWIRINGS = 3, 60
MATCH_SEED, BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 20_261_222, 20_261_222, 10_000
REFUTE_BELOW = 0.10
SPACING_TOL = 1e-6  # on the mean log distance; a rerun on this machine is expected to be identical


@dataclass(frozen=True)
class Models:
    """The held-out critic, and the image tower and observer of the archive's own filing rule."""

    critic: HeldOutDetailCritic
    clip: BaseEncoder
    observer: EoTSemanticEfeObserver


@dataclass(frozen=True)
class Unit:
    """One result file: ``load`` returns genomes, filed names (``None``: file them by the archive's rule) and extra fields."""

    key: str
    arm: str
    seed: int | None
    inputs: tuple[Path, ...]
    load: Callable[[], tuple[list[Genome], list[str] | None, dict[str, Any]]]
    palette: str = "hsv"


# --- pictures and names ---------------------------------------------------------------------------------------------

def luminance_sd(images: torch.Tensor) -> torch.Tensor:
    """SD of the luminance over the pixels, shape ``(B,)``, as in ``DetailAwareEoTCritic.compute_visibility_regularization``."""
    x = images.detach().float().clamp(0.0, 1.0)  # (B, 3, H, W)
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).std(dim=(1, 2), unbiased=False)


def file_pictures(images: torch.Tensor, models: Models, rule: dict[str, Any]) -> tuple[list[str], list[float]]:
    """Best name and its margin under ViT-B/32 for each picture, by the rule that filed the archive.

    ``CascadingExaptationRunner.run`` files a candidate under ``details.best_concept_labels``, which
    ``_encode_and_score_population`` obtains from ``encode_with_jitter`` (the picture and its half-pixel shift) and
    ``EoTSemanticEfeObserver``: the name with the highest cosine similarity averaged over the two views. The same
    two calls are made here. The archive also asks for a positive margin; the null pictures are filed without it.
    """
    batch = models.clip.encode_with_jitter(images, num_views=rule["jitter_views"], max_shift_px=rule["jitter_max_shift_px"])
    details = models.observer.score_split(dino_batch=None, clip_views=batch.view_embeddings)  # (B, 2, D)
    return list(details.best_concept_labels), details.eot_margin.tolist()


def ranks_of(margins: np.ndarray, filed: Sequence[str], names: Sequence[str] = NAMES) -> list[int]:
    """Rank of each filed name among the names, 1 for the highest margin; ``margins`` has shape ``(B, K)``."""
    m = np.asarray(margins, dtype=np.float64)
    own = m[np.arange(len(filed)), [list(names).index(f) for f in filed]]  # (B,)
    return (1 + (m > own[:, None]).sum(axis=1)).tolist()


def first_with_near_names(margins: np.ndarray, filed: Sequence[str], names: Sequence[str] = NAMES) -> list[bool]:
    """Whether the name with the highest margin is the filed one or a near name of it."""
    group = {n: g for g in NEAR_NAMES for n in g}
    return [group.get(names[int(k)], names[int(k)]) == group.get(f, f) for k, f in zip(np.argmax(margins, axis=1), filed)]


def permuted_name_share(margins: np.ndarray, filed: Sequence[str], names: Sequence[str], within: int) -> float:
    r"""Share of filed names ranked within ``within`` after the names are permuted, averaged over all permutations.

    Each picture receives each filed name equally often, so the mean is $n^{-2} \sum_{i,j} [\mathrm{rank}_i(c_j) \le w]$.
    """
    n = len(filed)
    return float(np.mean([[r <= within for r in ranks_of(margins, [c] * n, names)] for c in filed]))


def match_by_size(leaders: Sequence[int], pool: Sequence[int], seed: int) -> list[dict[str, Any]]:
    """Three pool members per leader with the same number of hidden nodes within one, without replacement.

    Leaders are served in the given order. If fewer than three unused members lie within the tolerance, it is
    widened by one step at a time until three do; the draw is then made from all unused members within it.
    """
    if len(pool) < PER_LEADER * len(leaders):
        raise ValueError(f"the pool has fewer than {PER_LEADER} members per leader")
    rng, free, out = random.Random(seed), set(range(len(pool))), []
    for h in leaders:
        tolerance = 1
        while len(near := sorted(i for i in free if abs(pool[i] - h) <= tolerance)) < PER_LEADER:
            tolerance += 1
        picks = rng.sample(near, PER_LEADER)
        free -= set(picks)
        out.append({"picks": picks, "tolerance": tolerance})
    return out


# --- statistics -----------------------------------------------------------------------------------------------------

def decide(lo: float, hi: float) -> str:
    """Decision rule of the protocol; if both criteria are met, the refutation counts."""
    if hi < REFUTE_BELOW:
        return "refuted"
    return "supported" if lo > 0.0 else "undecided"


def critic_gate(ranks: Sequence[int]) -> bool:
    """Right name first for at least two of the three released pictures, and among the first three for the third."""
    r = sorted(ranks)
    return r[1] == 1 and r[2] <= 3


def runs_and_names_interval(
    hits_a: np.ndarray, n_a: np.ndarray, hits_b: np.ndarray, n_b: np.ndarray, *, draws: int, seed: int
) -> dict[str, Any]:
    r"""Percentile 95% interval of the difference of mean shares when runs and names are drawn again together.

    All arrays have shape ``(R, K)``: pictures of a run filed under a name, and those of them with that name first. A draw
    takes $R$ runs with replacement in each arm and $K$ names with replacement, common to both arms, with multiplicities
    $w_k$; the share of run $r$ is $\sum_k w_k h_{rk} / \sum_k w_k n_{rk}$. A run without a picture under a drawn name
    leaves the mean of its arm; a draw that empties an arm is dropped and counted.
    """
    rng, k = np.random.default_rng(seed), n_a.shape[1]
    w = rng.multinomial(k, np.full(k, 1.0 / k), size=draws).astype(np.float64)  # (draws, K)

    def _product(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # In torch: NumPy's own MKL starts a second OpenMP runtime in this interpreter, which aborts the process.
        return (torch.from_numpy(x) @ torch.tensor(np.asarray(y, dtype=np.float64))).numpy()

    def _arm(hits: np.ndarray, n: np.ndarray) -> np.ndarray:
        runs = n.shape[0]
        u = rng.multinomial(runs, np.full(runs, 1.0 / runs), size=draws)  # (draws, R)
        size, first = _product(w, n.T), _product(w, hits.T)  # (draws, R)
        share = np.divide(first, size, out=np.zeros_like(size), where=size > 0)
        kept = u * (size > 0)
        total = kept.sum(axis=1)
        return np.divide((kept * share).sum(axis=1), total, out=np.full(draws, np.nan), where=total > 0)

    diff = _arm(hits_a, n_a) - _arm(hits_b, n_b)
    ok = diff[np.isfinite(diff)]
    lo, hi = np.quantile(ok, [0.025, 0.975])
    return {"ci_low": float(lo), "ci_high": float(hi), "draws": int(draws), "draws_dropped": int(draws - ok.size)}


def log_spacing(embeddings: torch.Tensor, num_winners: int) -> float:
    """Mean log distance to the nearest neighbor among ``num_winners`` distinct winners spread evenly over the run.

    Definition of ``selectors_against_chance`` in ``scripts/recompute_text_numbers_2026_12_22.py``: a winner within
    1e-3 of an earlier one is a repetition. Fewer distinct winners than asked for raise an error.
    """
    z = torch.nn.functional.normalize(embeddings.double(), dim=1)  # (N, d)
    distance = (2 - 2 * z @ z.T).clamp_min(0).sqrt()
    distinct = z[~torch.tril(distance < 1e-3, diagonal=-1).any(dim=1)]
    if len(distinct) < num_winners:
        raise ValueError(f"only {len(distinct)} distinct winners, {num_winners} needed")
    u = distinct[torch.linspace(0, len(distinct) - 1, num_winners).round().long()]
    d = torch.cdist(u, u)
    d.fill_diagonal_(math.inf)
    return float(d.min(dim=1).values.log().mean())


# --- inputs and plan ------------------------------------------------------------------------------------------------

def _rel(path: Path) -> str:
    p = path.resolve()
    return p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _leaders(checkpoint: Path) -> tuple[list[str], list[Genome]]:
    """Niche names in sorted order and the top elite of each, as ``evaluate_archive_heldout`` takes them."""
    niches = archive_from_checkpoint(safe_load_checkpoint(checkpoint)).niches
    return sorted(niches), [niches[c][0].genome for c in sorted(niches)]


@lru_cache(maxsize=None)
def _winners(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _load_leaders(checkpoint: Path) -> tuple[list[Genome], list[str], dict[str, Any]]:
    names, genomes = _leaders(checkpoint)
    return genomes, names, {}


def _load_null(winners: Path, checkpoint: Path, seed: int) -> tuple[list[Genome], None, dict[str, Any]]:
    pool = _winners(winners)
    names, leaders = _leaders(checkpoint)
    pool_sizes = [sum(int(n["kind"]) == 1 for n in g["nodes"]) for g in pool]  # NodeKind.HIDDEN
    matches = match_by_size([len(g.hidden_ids()) for g in leaders], pool_sizes, seed=MATCH_SEED + seed)
    picks = [i for m in matches for i in m["picks"]]
    return [Genome.from_dict(pool[i]) for i in picks], None, {
        "winner_index": picks,
        "generation": [int(pool[i]["gen"]) for i in picks],
        "leader": [n for n in names for _ in range(PER_LEADER)],
        "leader_hidden": [len(g.hidden_ids()) for g in leaders for _ in range(PER_LEADER)],
        "tolerance": [m["tolerance"] for m in matches],
    }


def _load_stored(paths: Sequence[Path], names: Sequence[str]) -> tuple[list[Genome], list[str], dict[str, Any]]:
    return [Genome.from_dict(_json(p)["genome"]) for p in paths], list(names), {}


def _archive_rule(configs: Sequence[Path], problems: list[str]) -> dict[str, Any]:
    """The filing rule, the renderer and the flatness threshold that the stored Cascading runs used."""
    rules = []
    for path in configs:
        c = _json(path)
        rules.append({
            "clip_model": c["encoder"]["model_name"].split("+", 1)[1].strip(),
            "jitter_views": int(c["encoder"]["jitter_views"]), "jitter_max_shift_px": float(c["encoder"]["jitter_max_shift_px"]),
            "tau": float(c["observer"]["tau"]), "gamma_amb": float(c["observer"]["gamma_amb"]),
            "flat_below_luminance_sd": float(c["cascading"]["burst_min_contrast"]),
            "render_size": int(c["cppn"]["render_size"]), "color_mode": c["cppn"]["color_mode"], "activations": c["cppn"]["activations"],
        })
    if not rules:
        return {}
    if any(r != rules[0] for r in rules):
        problems.append("the stored Cascading runs do not share one configuration")
    if (rules[0]["render_size"], rules[0]["color_mode"], rules[0]["activations"]) != (RENDER_SIZE, "hsv", CPPNConfig().activations):
        problems.append("the stored archives were not rendered as this script renders them")
    if rules[0]["clip_model"] == DEFAULT_HELDOUT_MODEL:
        problems.append("the held-out critic is the model that filed the archive")
    return rules[0]


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Check every input and list the units; what is missing or wrong is collected under ``problems``."""
    problems: list[str] = []
    units: list[Unit] = []

    def _have(*paths: Path) -> bool:
        gone = [p for p in paths if not p.exists()]
        problems.extend(f"missing: {_rel(p)}" for p in gone)
        return not gone

    checkpoints: dict[tuple[str, int], Path] = {}
    for arm in ARMS:
        for seed in args.seeds:
            folder = args.run_dir / f"seed_{seed}" / arm
            try:
                ck = checkpoints[arm, seed] = final_checkpoint(folder)
            except FileNotFoundError:
                problems.append(f"missing: checkpoints of {_rel(folder)}")
                continue
            units.append(Unit(f"{arm}_seed{seed}", arm, seed, (ck,), lambda ck=ck: _load_leaders(ck)))
    configs = [args.run_dir / f"seed_{s}" / TREATMENT / "config.json" for s in args.seeds]
    rule = _archive_rule([p for p in configs if _have(p)], problems)

    for seed in args.seeds:
        run = args.random_dir / "runs" / f"{NULL_ARM}_seed{seed}"
        winners, summary = run / "winner_genomes.json.gz", run / "run_summary.json"
        if not _have(winners, summary, run / "checkpoints" / "gen_0199.pt") or (TREATMENT, seed) not in checkpoints:
            continue
        s = _json(summary)
        selection = s["config"]["selection"]
        if {k: s[k] for k in BUDGET} != BUDGET or (selection["mode"], float(selection["beta"]), s["clones_barred"]) != ("boltzmann", 0.0, True):
            problems.append(f"{_rel(run)} is not a run of {NULL_ARM} at the budget of the protocol")
        if rule and s["config"]["cppn"]["activations"] != rule["activations"]:
            problems.append(f"{_rel(run)} has other activation functions than the archives")
        ck = checkpoints[TREATMENT, seed]
        units.append(Unit(f"{NULL}_seed{seed}", NULL, seed, (winners, ck), lambda w=winners, c=ck, s=seed: _load_null(w, c, s)))
    _have(args.random_dir / "runs" / REFERENCE_RUN / "checkpoints" / "gen_0199.pt",
          args.reference_dir / "runs" / REFERENCE_RUN / "checkpoints" / "gen_0199.pt", args.stored_heldout,
          *(args.rff_dir / "runs" / f"{RFF_ARM}_seed{s}" / "checkpoints" / "gen_0199.pt" for s in args.seeds))

    stored = args.picbreeder_dir / "units"
    released = tuple(stored / n / "picbreeder_levels.json" for n in RELEASED)
    if _have(*released):
        units.append(Unit("released", "released", None, released, lambda: _load_stored(released, RELEASED), "picbreeder"))
    for name in RELEASED:
        paths = tuple(sorted((stored / name).glob("r2_*.json")))
        if len(paths) != REWIRINGS:
            problems.append(f"{len(paths)} stored rewirings of {name}, {REWIRINGS} needed")
        else:
            units.append(Unit(f"rewired_{name}", "rewired", None, paths, lambda p=paths, n=name: _load_stored(p, [n] * len(p)), "picbreeder"))

    settings = {
        "experiment": EXPERIMENT, "names": list(NAMES), "name_prompts_b32": list(CONCRETE_CONCEPT_PROMPTS_64),
        "abstract_prompts_b32": list(ABSTRACT_CONTROL_PROMPTS_10), "archive_rule": rule, "critic_model": DEFAULT_HELDOUT_MODEL,
        "critic_views": VIEWS, "critic_view_seed": VIEW_SEED, "critic_templates": list(HELDOUT_POSITIVE_TEMPLATES),
        "critic_negatives": list(HELDOUT_NEGATIVE_PROMPTS), "render_size": RENDER_SIZE, "batch_size": BATCH_SIZE,
        "per_leader": PER_LEADER, "match_seed": MATCH_SEED, "picbreeder_cppn": dict(load_config(REPO_ROOT / PICBREEDER_CONFIG).cppn.__dict__),
    }
    return {"units": units, "problems": problems, "settings": settings, "checkpoints": checkpoints}


def fingerprint(unit: Unit, settings: dict[str, Any]) -> str:
    """Hash of the settings and of the content of the unit's inputs."""
    return config_hash({"settings": settings, "unit": unit.key, "inputs": [file_sha256(p) for p in unit.inputs]})


def check_output_dir(out_dir: Path, input_dirs: Sequence[Path]) -> None:
    """Refuse a folder that lies in an input folder or holds files of something other than this experiment."""
    out = out_dir.resolve()
    if any(out == d.resolve() or out.is_relative_to(d.resolve()) for d in input_dirs):
        raise SystemExit(f"{_rel(out_dir)} belongs to the stored inputs; choose another folder.")
    marker = out_dir / "manifest.json"
    if out_dir.exists() and any(out_dir.iterdir()) and not (marker.exists() and _json(marker).get("experiment") == EXPERIMENT):
        raise SystemExit(f"{_rel(out_dir)} holds results of something else; choose another folder.")


# --- scoring --------------------------------------------------------------------------------------------------------

def load_models(settings: dict[str, Any]) -> Models:
    """The two CLIP models, from the local cache."""
    rule = settings["archive_rule"]
    return Models(
        critic=HeldOutDetailCritic.from_clip(settings["critic_model"], num_views=VIEWS, view_seed=VIEW_SEED),
        clip=CLIPEncoder(model_name=rule["clip_model"], device="cpu", cpu_bf16=True),
        # lambda_epi = 0 lets the observer score without DINOv2, which has no part in the name.
        observer=EoTSemanticEfeObserver.from_clip_model(rule["clip_model"], lambda_epi=0.0, tau=rule["tau"], gamma_amb=rule["gamma_amb"], num_features=4),
    )


def score_unit(unit: Unit, renderer: CPPNRenderer, models: Models, rule: dict[str, Any]) -> dict[str, Any]:
    """Render the pictures of a unit, file them under ViT-B/32 and score all names under the held-out critic."""
    genomes, filed, extra = unit.load()
    margins: list[list[float]] = []
    best: list[str] = []
    best_margin: list[float] = []
    sd: list[float] = []
    for start in range(0, len(genomes), BATCH_SIZE):  # the batches of evaluate_archive_heldout
        images = renderer.render_batch(genomes[start : start + BATCH_SIZE], render_size=RENDER_SIZE)  # (B, 3, H, W)
        margins.extend(models.critic.score_names(images, NAMES).tolist())  # (B, 64)
        names, eot = file_pictures(images, models, rule)
        best.extend(names)
        best_margin.extend(eot)
        sd.extend(luminance_sd(images).tolist())
    return {"unit": unit.key, "arm": unit.arm, "seed": unit.seed, "filed": filed if filed is not None else best,
            "best_name_b32": best, "best_margin_b32": best_margin, "genome_id": [int(g.genome_id) for g in genomes],
            "hidden": [len(g.hidden_ids()) for g in genomes], "luminance_sd": sd, "margins": margins, **extra}


# --- analysis -------------------------------------------------------------------------------------------------------

def _archive(run: Path) -> torch.Tensor:
    return safe_load_checkpoint(run / "checkpoints" / "gen_0199.pt", deserialize_genomes=False)["archive_embeddings"]


def analyze(args: argparse.Namespace, units: dict[str, dict[str, Any]], settings: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """All checks, then the outcome; returns the JSON report and the lines that are printed."""
    seeds, lines, checks = list(args.seeds), [], {}

    def _say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    def _check(number: int, passed: bool, text: str) -> None:
        checks[str(number)] = {"pass": bool(passed), "text": text}
        _say(f"CHECK {number} [{'PASS' if passed else 'FAIL'}] {text}")

    m = {k: np.asarray(u["margins"], dtype=np.float64) for k, u in units.items()}  # each (B, 64)
    for k, u in units.items():  # a comparison with NaN is false and would count as rank 1
        if not (np.isfinite(m[k]).all() and np.isfinite(np.asarray(u["luminance_sd"], dtype=np.float64)).all()):
            raise SystemExit(f"{k}: a margin or a luminance SD is not finite; no analysis.")
    departs = "" if tuple(seeds) == SEEDS else f" [NOT THE PROTOCOL: seeds {seeds}]"
    own = {k: m[k][np.arange(len(u["filed"])), [NAMES.index(f) for f in u["filed"]]] for k, u in units.items()}
    rank = {k: np.asarray(ranks_of(m[k], u["filed"])) for k, u in units.items()}

    # Check 1: the stored counts of niches above zero.
    stored = _json(args.stored_heldout)["per_seed"]
    same, gap, parts = True, 0.0, []
    for arm in ARMS:
        new = [(int((own[f"{arm}_seed{s}"] > 0).sum()), len(own[f"{arm}_seed{s}"])) for s in seeds]
        old = [(stored[str(s)][arm]["num_niches_heldout_positive"], stored[str(s)][arm]["num_niches"]) for s in seeds]
        same &= new == old and all([r["concept_label"] for r in stored[str(s)][arm]["per_niche"]] == units[f"{arm}_seed{s}"]["filed"] for s in seeds)
        if same:
            gap = max(gap, *(float(np.abs(own[f"{arm}_seed{s}"] - [r["heldout_margin"] for r in stored[str(s)][arm]["per_niche"]]).max()) for s in seeds))
        (a, n), (b, k) = np.mean(new, axis=0), np.mean(old, axis=0)
        parts.append(f"{arm} {a:.1f} of {n:.1f} (stored {b:.1f} of {k:.1f})")
    _check(1, same, "niches above zero, same count in every run: " + "; ".join(parts) + (f"; largest change of a margin {gap:.1e}" if same else ""))

    # Checks 2 and 3: the released pictures.
    shown = ", ".join(f"{n} rank {r} margin {v:+.4f}" for n, r, v in zip(RELEASED, rank["released"], own["released"]))
    gate = critic_gate(rank["released"].tolist())
    _check(2, gate, f"gate for the critic, right name first for two of three and within three for the third: {shown}"
           + ("" if gate else "; the stored counts of niches above zero are withdrawn, comparisons between regimes remain"))
    below = int((own["released"] < 0).sum())
    _check(3, below < 2, f"{below} of 3 released pictures below zero on their own name"
           + ("; every count of niches above zero leaves the text" if below >= 2 else ""))

    # Check 4: no copies, and the rerun of one stored seed.
    runs = {s: _json(args.random_dir / "runs" / f"{NULL_ARM}_seed{s}" / "run_summary.json") for s in seeds}
    copies, present = (sum(int(r[k]) for r in runs.values()) for k in ("clone_winners_total", "clones_in_population_total"))
    fresh, before = (log_spacing(_archive(d / "runs" / REFERENCE_RUN), args.num_winners) for d in (args.random_dir, args.reference_dir))
    _check(4, copies == 0 and present > 0 and abs(fresh - before) <= SPACING_TOL,
           f"{copies} copies among the winners of the random-parent runs ({present} carried in the populations); "
           f"spacing of {REFERENCE_RUN} {math.exp(fresh):.6f}, stored {math.exp(before):.6f}")
    failed = [f"CHECK {c}" for c in ("1", "2", "4") if not checks[c]["pass"]]
    warning = f" [NOT VALID AS IT STANDS: {', '.join(failed)} failed]" if failed else ""

    # Primary outcome.
    def _keys(arm: str) -> list[str]:
        return [f"{arm}_seed{s}" for s in seeds]

    share = {arm: [float((rank[k] == 1).mean()) for k in _keys(arm)] for arm in (*ARMS, NULL)}
    primary = two_sample_comparison(share[TREATMENT], share[NULL])

    def _by_name(arm: str) -> tuple[np.ndarray, np.ndarray]:
        hits, counts = np.zeros((len(seeds), len(NAMES))), np.zeros((len(seeds), len(NAMES)))
        for r, k in enumerate(_keys(arm)):
            index = [NAMES.index(f) for f in units[k]["filed"]]
            np.add.at(counts[r], index, 1.0)
            np.add.at(hits[r], index, (rank[k] == 1).astype(float))
        return hits, counts

    names_ci = runs_and_names_interval(*_by_name(TREATMENT), *_by_name(NULL), draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    verdict, lo, hi = decide(primary["ci_low"], primary["ci_high"]), primary["ci_low"], primary["ci_high"]
    pt = lambda v: f"{100 * v:.1f}"  # noqa: E731
    _say(f"PRIMARY filed name first: Cascading {pt(primary['mean_a'])}%, random parents {pt(primary['mean_b'])}%, difference "
         f"{pt(primary['mean_diff'])} points [{pt(lo)}, {pt(hi)}] (Welch over runs), exact permutation p = {primary['p_two_sided']:.5f} "
         f"({primary['num_splits']} splits){departs}")
    _say(f"Second interval, runs and names resampled together: [{pt(names_ci['ci_low'])}, {pt(names_ci['ci_high'])}] points, "
         f"{names_ci['draws']} draws, {names_ci['draws_dropped']} dropped; under it the rule would read {decide(names_ci['ci_low'], names_ci['ci_high'])}{warning}{departs}")
    both = "; both criteria are met, the refutation counts" if verdict == "refuted" and lo > 0 else ""
    _say(f"VERDICT: {verdict}; difference {pt(primary['mean_diff'])} points [{pt(lo)}, {pt(hi)}]{both}{warning}{departs}")

    # Described, without a test.
    described: dict[str, Any] = {"first": share}
    described["within_three"] = {a: [float((rank[k] <= 3).mean()) for k in _keys(a)] for a in share}
    described["first_near_names_merged"] = {a: [float(np.mean(first_with_near_names(m[k], units[k]["filed"]))) for k in _keys(a)] for a in share}
    described["leaders_with_permuted_names"] = {w: [permuted_name_share(m[k], units[k]["filed"], NAMES, n) for k in _keys(TREATMENT)]
                                                for w, n in (("first", 1), ("within_three", 3))}
    for key, label in (("first", "filed name first"), ("within_three", "within the first three"), ("first_near_names_merged", "first, near names merged")):
        _say(f"Described, {label}: " + ", ".join(f"{a} {pt(np.mean(v))}%" for a, v in described[key].items()))
    _say("Described, Cascading leaders with permuted names (mean over all permutations): "
         + ", ".join(f"{w} {pt(np.mean(v))}%" for w, v in described["leaders_with_permuted_names"].items()))
    described["rewired"] = {n: {"source_name_first": float((rank[f"rewired_{n}"] == 1).mean()), "source_name_within_three": float((rank[f"rewired_{n}"] <= 3).mean()),
                                "own_b32_name_first": float(np.mean(np.asarray(ranks_of(m[f"rewired_{n}"], units[f"rewired_{n}"]["best_name_b32"])) == 1))} for n in RELEASED}
    _say("Described, rewirings: " + "; ".join(f"{n}: name of the source first {pt(v['source_name_first'])}%, own ViT-B/32 name first {pt(v['own_b32_name_first'])}%"
                                              for n, v in described["rewired"].items()))
    pooled = np.concatenate([own[k] for k in _keys(NULL)])
    threshold = float(np.quantile(pooled, 0.95, method="higher"))
    described["restated_counts"] = {"margin": threshold, "unselected_share_above_it": float((pooled > threshold).mean()), "unselected_share_above_zero": float((pooled > 0).mean()),
                                    **{a: [int((own[k] > threshold).sum()) for k in _keys(a)] for a in ARMS}}
    _say(f"Described, niches above the margin {threshold:+.4f} that 5% of the unselected pictures exceed: "
         + ", ".join(f"{a} {np.mean(described['restated_counts'][a]):.1f}" for a in ARMS)
         + f"; share of unselected pictures above zero {pt((pooled > 0).mean())}%")
    refiled = float(np.mean([b == f for k in _keys(TREATMENT) for b, f in zip(units[k]["best_name_b32"], units[k]["filed"])]))
    described["leaders_whose_niche_is_their_best_b32_name"] = refiled
    _say(f"Described, Cascading leaders whose niche is also their best ViT-B/32 name: {pt(refiled)}% (bursts may file under their target)")

    # Sensitivity: without nearly constant pictures.
    limit = settings["archive_rule"]["flat_below_luminance_sd"]
    flat = {k: np.asarray(u["luminance_sd"]) < limit for k, u in units.items()}
    flat_share = {a: float(np.concatenate([flat[k] for k in _keys(a)]).mean()) for a in (TREATMENT, NULL)}
    text = f"Sensitivity, nearly constant pictures (luminance SD below {limit}): Cascading {pt(flat_share[TREATMENT])}%, random parents {pt(flat_share[NULL])}%"
    sensitivity: dict[str, Any] = {"share_flat": flat_share}
    if all((~flat[k]).any() for a in flat_share for k in _keys(a)):
        c = sensitivity["comparison"] = two_sample_comparison(*([float((rank[k][~flat[k]] == 1).mean()) for k in _keys(a)] for a in (TREATMENT, NULL)))
        text += f"; difference without them {pt(c['mean_diff'])} points [{pt(c['ci_low'])}, {pt(c['ci_high'])}], p = {c['p_two_sided']:.5f}"
    else:
        text += "; a run has no other picture, so the difference without them is not computed"
    _say(text)

    # Matching.
    widened = [{"seed": s, "leader": u["leader"][PER_LEADER * i], "hidden": u["leader_hidden"][PER_LEADER * i], "tolerance": t}
               for s in seeds for u in [units[f"{NULL}_seed{s}"]] for i, t in enumerate(u["tolerance"]) if t > 1]
    sizes = {a: np.concatenate([units[k]["hidden"] for k in _keys(a)]) for a in (TREATMENT, NULL)}
    matching = {"pictures": int(sizes[NULL].size), "leaders": int(sizes[TREATMENT].size), "widened": widened, "widening_steps": sum(w["tolerance"] - 1 for w in widened),
                "largest_tolerance": max([w["tolerance"] for w in widened], default=1), "mean_hidden": {a: float(v.mean()) for a, v in sizes.items()}}
    _say(f"Matching by size: {matching['pictures']} pictures for {matching['leaders']} leaders, tolerance widened for {len(widened)} leaders "
         f"({matching['widening_steps']} steps, largest tolerance {matching['largest_tolerance']}); mean hidden nodes "
         f"{matching['mean_hidden'][TREATMENT]:.2f} and {matching['mean_hidden'][NULL]:.2f}")

    # By-product.
    try:
        d = [log_spacing(_archive(args.rff_dir / "runs" / f"{RFF_ARM}_seed{s}"), args.num_winners)
             - log_spacing(_archive(args.random_dir / "runs" / f"{NULL_ARM}_seed{s}"), args.num_winners) for s in seeds]
        test, ci = exact_sign_flip_test(d), paired_t_interval(d)
        spacing: dict[str, Any] = {"log_ratio": d, "ratio": math.exp(np.mean(d)), "ci_low": math.exp(ci[0]), "ci_high": math.exp(ci[1]), **test}
        by = ("" if checks["4"]["pass"] else " [NOT VALID AS IT STANDS: CHECK 4 failed]") + departs
        by += "" if args.num_winners == NUM_WINNERS else f" [NOT THE PROTOCOL: {args.num_winners} winners]"
        _say(f"BY-PRODUCT spacing of RFF-BLR over random parents, copies barred, {args.num_winners} distinct winners: {spacing['ratio']:.2f} "
             f"[{spacing['ci_low']:.2f}, {spacing['ci_high']:.2f}], wider on {test['positive']}/{test['n']}, exact sign-flip p = {test['p_two_sided']:.4f}{by}")
    except ValueError as exc:
        spacing = {"not_computed": str(exc)}
        _say(f"BY-PRODUCT not computed: {exc}")

    report = {"experiment": EXPERIMENT, "seeds": seeds, "protocol_design": not departs and args.num_winners == NUM_WINNERS, "checks": checks, "failed_gates": failed,
              "primary": {**primary, "share_by_run": {a: share[a] for a in (TREATMENT, NULL)}, "runs_and_names": names_ci, "refute_below": REFUTE_BELOW, "verdict": verdict},
              "described": described, "sensitivity_without_flat": sensitivity, "matching": matching, "spacing": spacing,
              "released": {n: {"rank": int(r), "margin": float(v), "best_name_b32": b} for n, r, v, b in
                           zip(RELEASED, rank["released"], own["released"], units["released"]["best_name_b32"])}}
    return report, lines


# --- command line ---------------------------------------------------------------------------------------------------

def _path(text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else REPO_ROOT / p


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--run-dir", type=_path, default="outputs/paper1/phase12_cascading_10seed")
    p.add_argument("--stored-heldout", type=_path, default="outputs/paper1/phase12_cascading_10seed_heldout/summary.json")
    p.add_argument("--random-dir", type=_path, default="outputs/paper1/uniform_random_barred_10seed")
    p.add_argument("--rff-dir", type=_path, default="outputs/paper1/knn_clone_control_10seed")
    p.add_argument("--reference-dir", type=_path, default="outputs/paper1/shift_penalty_control_10seed", help="Holds the stored rff_blr_reference_seed42.")
    p.add_argument("--picbreeder-dir", type=_path, default="outputs/paper1/picbreeder_positive_control")
    p.add_argument("--output-dir", type=_path, default="outputs/paper1/forced_choice_10seed")
    p.add_argument("--num-winners", type=int, default=NUM_WINNERS, help="Distinct winners per run in the spacing by-product.")
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="Reuse the units whose fingerprint matches.")
    p.add_argument("--dry-run", action="store_true", help="Check the inputs and print the plan; load no model and write nothing.")
    args = p.parse_args(argv)
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine.")
    torch.set_num_threads(int(args.num_threads))
    out_dir: Path = args.output_dir
    check_output_dir(out_dir, [args.run_dir, args.stored_heldout.parent, args.random_dir, args.rff_dir, args.reference_dir, args.picbreeder_dir])

    plan = build_plan(args)
    units, problems, settings = plan["units"], plan["problems"], plan["settings"]
    per_run = {s: len(_leaders(plan["checkpoints"][TREATMENT, s])[0]) for s in args.seeds if (TREATMENT, s) in plan["checkpoints"]}
    if args.dry_run:
        leaders = {a: sum(len(_leaders(c)[0]) for (arm, _), c in plan["checkpoints"].items() if arm == a) for a in ARMS}
        planned = [*leaders.values(), PER_LEADER * sum(per_run.values()), len(RELEASED), REWIRINGS * len(RELEASED)]
        print(f"plan of {EXPERIMENT}: {len(args.seeds)} seeds {args.seeds}{'' if tuple(args.seeds) == SEEDS else ' (NOT the ten seeds of the protocol)'}")
        print("  leaders: " + ", ".join(f"{a} {n}" for a, n in leaders.items()))
        print(f"  random parents: {planned[3]} pictures, {PER_LEADER} per Cascading leader, matched within one hidden node, widened if fewer than {PER_LEADER} are left, seed {MATCH_SEED} plus the run seed")
        matched = [u.load()[2] for u in units if u.arm == NULL]
        if matched:
            wide = [t for x in matched for t in x["tolerance"] if t > 1]
            print(f"    in {len(matched)} runs on disk: tolerance widened for {len(wide)} leaders ({sum(wide) - len(wide)} steps, largest tolerance {max(wide, default=1)})")
        print(f"  released pictures: {planned[4]}; stored rewirings: {planned[5]}")
        print(f"  {len(ARMS) * len(args.seeds) + len(args.seeds) + 1 + len(RELEASED)} units, {sum(planned)} pictures; {len(NAMES)} names; critic {DEFAULT_HELDOUT_MODEL}, "
              f"{VIEWS} views, view seed {VIEW_SEED}; filing rule {settings['archive_rule'].get('clip_model')}; {RENDER_SIZE} px")
        print(f"  permutation splits {math.comb(2 * len(args.seeds), len(args.seeds))}; interval over runs and names {BOOTSTRAP_DRAWS} draws, seed {BOOTSTRAP_SEED}; "
              f"refuted below {REFUTE_BELOW}; spacing among {args.num_winners} distinct winners")
        print(f"  output folder {_rel(out_dir)}: {'exists' if out_dir.exists() else 'new'}; threads {args.num_threads}")
        for text in problems:
            print(f"  problem: {text}")
        print(f"READY: {'no, ' + str(len(problems)) + ' problems' if problems else 'yes'}")
        return
    if problems:
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))

    unit_dir = out_dir / "units"
    if unit_dir.exists() and any(unit_dir.glob("*.json")) and not args.resume:
        raise SystemExit(f"{_rel(unit_dir)} holds finished units; pass --resume or choose another folder.")
    write_json_atomic(out_dir / "manifest.json", {"experiment": EXPERIMENT, "settings": settings, "units": [u.key for u in units]})
    t0 = time.perf_counter()
    done: dict[str, dict[str, Any]] = {}
    prints = {u.key: fingerprint(u, settings) for u in units}
    for u in units:
        path = unit_dir / f"{u.key}.json"
        if path.exists() and (record := _json(path)).get("fingerprint") == prints[u.key]:
            done[u.key] = record
    todo = [u for u in units if u.key not in done]
    print(f"{len(done)} units reused, {len(todo)} to compute", flush=True)
    if todo:
        models = load_models(settings)
        renderers = {"hsv": CPPNRenderer(CPPNConfig(render_size=RENDER_SIZE, color_mode="hsv"), device="cpu"),
                     "picbreeder": CPPNRenderer(CPPNConfig(**settings["picbreeder_cppn"]), device="cpu")}
        for i, u in enumerate(todo, 1):
            record = {"fingerprint": prints[u.key], **score_unit(u, renderers[u.palette], models, settings["archive_rule"])}
            write_json_atomic(unit_dir / f"{u.key}.json", record)
            done[u.key] = _json(unit_dir / f"{u.key}.json")
            print(f"[{i}/{len(todo)}] {u.key}: {len(record['filed'])} pictures, {time.perf_counter() - t0:.0f} s", flush=True)

    report, lines = analyze(args, done, settings)
    path = out_dir / "analysis.json"
    write_json_atomic(path, report)
    write_provenance(path, build_provenance({"settings": settings, "seeds": args.seeds, "num_winners": args.num_winners, "bootstrap": [BOOTSTRAP_DRAWS, BOOTSTRAP_SEED],
                                             "inputs": {k: _rel(getattr(args, k)) for k in ("run_dir", "stored_heldout", "random_dir", "rff_dir", "reference_dir", "picbreeder_dir")}},
                                            repo_root=REPO_ROOT, upstream=prints))
    first = next(i for i, text in enumerate(lines) if text.startswith("PRIMARY"))
    body = ["# Forced choice among the 64 names", "", "## Checks", "", *(f"{t}\n" for t in lines[:first]), "## Outcome", "", *(f"{t}\n" for t in lines[first:])]
    (out_dir / "REPORT.md").write_text("\n".join(body), encoding="utf-8")
    print(f"wrote {_rel(path)} and {_rel(out_dir / 'REPORT.md')}")


if __name__ == "__main__":
    main()

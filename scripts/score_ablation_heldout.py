r"""Score ablation with elite copies barred: archive spacing and the held-out critic (Paper 1, protocol 2).

Specification: section 2 of ``docs/hypotheses_2026-12-21_protocols.md``, including "Fixed on 22 December". The runs come
from ``scripts/run_phase10_ablation.py --bar-elite-copies``; this script evolves nothing.

Outcome of a run: with $z_1, \dots, z_n$ the $n = 1500$ images taken evenly over the run from its distinct winners (two
images count as one if their DINOv2 embeddings are identical), the spacing is

.. math::
    \ell = \frac{1}{n} \sum_i \log \Big( \min_{j \ne i} \lVert z_i - z_j \rVert + 10^{-6} \Big),

in DINOv2 and, for the same images, in CLIP ViT-B/32 space, as in ``score_ablation_in_clip`` of
``scripts/recompute_text_numbers_2026_12_22.py``. The difference full system minus no score is paired by seed and tested by
the exact sign-flip test; its 95% t interval, exponentiated, is the interval of the ratio.

Refuted if the upper limit of the DINOv2 ratio lies below 1.10; else supported if both intervals lie above 1; else
undecided. Before that, four checks: the same code returns the published ratios from the stored archives (0), no copy among
the winners (1), exact repeats without the score (2), equal settings (3). The published ratios were computed on 1,800 distinct
images drawn at random with seed 0, not evenly over the run; check 0 repeats that draw and prints the even one beside it.

The number 1500 was fixed after the runs and before their outcome was read. One run without the score holds only 1,529 distinct
images, since it chose an entirely black picture, drawn by ever new networks, 866 times. For the same reason check 2, which
takes every repeat for a copy, fails as it was written. Two further ratios stand beside the outcome: 1,800 images without the
seeds of shorter runs, and the seeds that satisfy check 2 one by one. Archive rank, held-out views, Control B and the
held-out critic (ViT-B/16, settings of ``scripts/score_cascading_heldout.py``) on the niche leaders of all 60 archives are
described and not tested. ``--resume`` reuses the critic's unit files whose fingerprint matches; ``--dry-run`` lists what is
missing, loads no model and computes no outcome.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


def _early_threads(argv: list[str], default: int = 8) -> int:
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

from score_cascading_heldout import DEFAULT_HELDOUT_MODEL, archive_from_checkpoint, final_checkpoint  # noqa: E402

from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.heldout_critic import (  # noqa: E402
    HELDOUT_NEGATIVE_PROMPTS,
    HELDOUT_POSITIVE_TEMPLATES,
    HeldOutDetailCritic,
    evaluate_archive_heldout,
)
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import exact_sign_flip_test, holm_adjust, paired_t_interval  # noqa: E402

EXPERIMENT = "score_ablation_barred"
STORED_DIR = "outputs/paper1/phase10_ablation_10seed"
BARRED_DIR = "outputs/paper1/phase10_ablation_10seed_barred"
SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067)
FULL, NO_SCORE, ONE_VIEW = "full_eot_efe", "control_a_no_bald", "control_b_no_eot"
ARMS: tuple[str, ...] = (FULL, NO_SCORE, ONE_VIEW)
LABELS = {FULL: "full system", NO_SCORE: "no score", ONE_VIEW: "one view"}
SPACES = {"dino": "DINOv2", "clip": "CLIP ViT-B/32"}
GENERATIONS = 200
NUM_IMAGES = 1800  # distinct images per run behind the published ratios
OUTCOME_IMAGES = 1500  # distinct images per run in the outcome
MAX_REPEATS = 40.0  # check 2: a tenth of the stored 394
REFUTE_BELOW = 1.10
PUBLISHED = {"dino": (1.29, 1.22, 1.35), "clip": (1.23, 1.13, 1.35)}  # ratio and interval of the stored runs, random draw
VIEWS, VIEW_SEED, RENDER_SIZE = 4, 8819, 112
DESCRIBED = {  # metrics of the ablation's own summary.json
    "final_dino_erank": "archive rank in DINOv2 space", "final_clip_erank": "archive rank in CLIP space",
    "heldout_view_pos_elite_frac": "share of elites with a positive margin on held-out views",
    "heldout_view_num_niches": "niches with a positive margin on held-out views",
}
CRITIC = {"archive_mean_heldout_margin": "mean margin of the niche leaders", "num_niches_heldout_positive": "leaders above zero", "num_niches": "niches"}

Runs = dict[tuple[str, str, int], Path]  # (set, arm, seed) -> final checkpoint


# --- spacing and decision -------------------------------------------------------------------------------------------

def log_spacing(z: torch.Tensor) -> float:
    """Mean log distance to the nearest neighbor of the normalized rows of ``z``, shape ``(n, d)``."""
    z = torch.nn.functional.normalize(z.double(), dim=1)
    d = torch.cdist(z, z)  # (n, n)
    d.fill_diagonal_(math.inf)
    return float(torch.log(d.min(dim=1).values + 1e-6).mean())


def read_archive(checkpoint: Path, random_subset: bool = False, num_images: int | None = None) -> dict[str, Any]:
    """Winners, distinct images, exact repeats, and the log spacing of ``num_images`` (``NUM_IMAGES``) distinct images in both spaces.

    The images are taken evenly over the run, or with ``random_subset`` by the draw behind the published ratios.
    """
    n = NUM_IMAGES if num_images is None else num_images
    stored = safe_load_checkpoint(checkpoint, deserialize_genomes=False)
    dino, clip = stored["archive_dino_embeddings"].float(), stored["archive_clip_embeddings"].float()  # (N, 384), (N, 512)
    first: dict[bytes, int] = {}
    times: Counter[bytes] = Counter()
    for i, row in enumerate(dino.numpy()):
        first.setdefault(row.tobytes(), i)
        times[row.tobytes()] += 1
    if len(first) < n:
        raise SystemExit(f"{_rel(checkpoint)}: only {len(first)} distinct images, {n} needed; no analysis.")
    keep = torch.tensor(list(first.values()))
    if random_subset:
        keep = keep[torch.randperm(len(keep), generator=torch.Generator().manual_seed(0))[:n]]
    else:
        keep = keep[torch.linspace(0, len(keep) - 1, n).round().long()]
    return {"winners": len(dino), "distinct": len(first), "repeats": len(dino) - len(first), "most_frequent": max(times.values()), "dino": log_spacing(dino[keep]), "clip": log_spacing(clip[keep])}


def spacing_distinct_in_both(checkpoints: Sequence[Path]) -> list[dict[str, float]]:
    """Spacing of images that are distinct in DINOv2 and in CLIP space, the same number for every archive.

    Images that differ in DINOv2 space can have one CLIP embedding, and each of them enters the mean of logarithms at the
    floor of ``log_spacing``. Here such images count once. The number is that of the archive with the fewest, at most
    ``OUTCOME_IMAGES``, taken evenly over each run.
    """
    sets = []
    for path in checkpoints:
        stored = safe_load_checkpoint(path, deserialize_genomes=False)
        z = {"dino": stored["archive_dino_embeddings"].float(), "clip": stored["archive_clip_embeddings"].float()}
        seen: dict[str, set[bytes]] = {"dino": set(), "clip": set()}
        keep = []
        for i in range(len(z["dino"])):
            row = {space: z[space][i].numpy().tobytes() for space in z}
            if all(row[space] not in seen[space] for space in z):
                keep.append(i)
            for space in z:
                seen[space].add(row[space])
        sets.append({space: v[torch.tensor(keep)] for space, v in z.items()})
    n = min(OUTCOME_IMAGES, *(len(s["dino"]) for s in sets))
    return [{"images": n, **{space: log_spacing(v[torch.linspace(0, len(v) - 1, n).round().long()]) for space, v in s.items()}} for s in sets]


def ratio(diffs: Sequence[float]) -> dict[str, Any]:
    r"""Ratio $e^{\bar d}$ of paired log differences with its 95% t interval, the seeds above 1 and their SD."""
    lo, hi = paired_t_interval(diffs)
    return {"ratio": math.exp(np.mean(diffs)), "ci_low": math.exp(lo), "ci_high": math.exp(hi), "wider": int(np.sum(np.asarray(diffs) > 0)),
            "n": len(diffs), "sd_log": float(np.std(diffs, ddof=1)), "log_ratio": list(diffs)}


def decide(dino: tuple[float, float], clip: tuple[float, float]) -> str:
    """Decision rule on the two intervals of the ratio; if both criteria are met, the refutation counts."""
    if dino[1] < REFUTE_BELOW:
        return "refuted"
    return "supported" if dino[0] > 1.0 and clip[0] > 1.0 else "undecided"


# --- inputs and checks ----------------------------------------------------------------------------------------------

def _rel(path: Path) -> str:
    p = path.resolve()
    return p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def find_runs(which: str, folder: Path, seeds: Sequence[int], problems: list[str]) -> Runs:
    """Final checkpoints of the three arms; what is missing is added to ``problems``."""
    if not folder.exists():
        problems.append(f"missing: folder {_rel(folder)} ({len(ARMS) * len(seeds)} runs and summary.json)")
        return {}
    if not (folder / "summary.json").exists():
        problems.append(f"missing: {_rel(folder / 'summary.json')}")
    found: Runs = {}
    for arm in ARMS:
        for seed in seeds:
            run = folder / arm / f"seed_{seed}"
            gone = [n for n in ("config.json", "summary.json") if not (run / n).exists()]
            try:
                found[which, arm, seed] = final_checkpoint(run)
            except FileNotFoundError:
                gone.append("checkpoints")
            if gone:
                problems.append(f"missing: {', '.join(gone)} of {_rel(run)}")
    return found


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    return {k: v for key, sub in value.items() for k, v in _flat(sub, f"{prefix}.{key}" if prefix else key).items()}


def settings_differences(stored: Path, barred: Path, seeds: Sequence[int]) -> list[str]:
    """Settings in which the new runs differ from the stored ones, apart from the bar on copies and the output path."""
    out: list[str] = []

    def _compare(where: str, a: dict[str, Any], b: dict[str, Any], ignore: str) -> None:
        x, y = _flat(a), _flat(b)
        out.extend(f"{where} {k}: {x.get(k, 'absent')} became {y.get(k, 'absent')}" for k in sorted(x.keys() | y.keys())
                   if k != ignore and x.get(k, "absent") != y.get(k, "absent"))

    def _settings(summary: dict[str, Any]) -> dict[str, Any]:
        return {**{k: summary[k] for k in ("schema_version", "generations", "seeds", "protocol")}, "regimes": {a: summary["regimes"][a]["config"] for a in ARMS}}

    _compare("summary.json", *(_settings(_json(d / "summary.json")) for d in (stored, barred)), ignore="protocol.bar_elite_copies")
    for arm in ARMS:
        for seed in seeds:
            _compare(f"{arm} seed {seed}", *(_json(d / arm / f"seed_{seed}" / "config.json") for d in (stored, barred)), ignore="diagnostics.output_dir")
    return out


def copies_in_run(run: Path) -> dict[str, Any]:
    """What a barred run stores about copies.

    ``_bar_copies`` counts a copy (``elite_copies_barred_total``) where it sets its score to minus infinity, and
    ``boltzmann_select`` never returns such a candidate. Every generation after the first holds ``neat.elitism`` copies.
    If the count equals their number, all copies were barred and none is among the winners. The checkpoints of a few
    generations also hold scores and winners and show the same directly.
    """
    summary, config = _json(run / "summary.json"), _json(run / "config.json")
    elitism, drawn, seen, checkpoints = int(config["neat"]["elitism"]), 0, 0, sorted((run / "checkpoints").glob("gen_*.pt"))
    for path in checkpoints:
        state = safe_load_checkpoint(path, deserialize_genomes=False)
        barred = {i for i, s in enumerate(state["last_scores"]) if s == -math.inf}
        drawn += len((barred | set(range(elitism))) & set(state["last_winner_idx"]))  # reproduction puts the copies first
        seen += len(barred)
    total, carried = int(summary.get("elite_copies_barred_total", 0)), elitism * (int(summary["generations"]) - 1)
    return {"barred": total, "carried": carried, "checkpoints": len(checkpoints), "barred_in_checkpoints": seen, "drawn_in_checkpoints": drawn,
            "pass": total > 0 and total == carried and drawn == 0 and seen == elitism * len(checkpoints)}


def check_output_dir(out_dir: Path, input_dirs: Sequence[Path]) -> None:
    """Refuse a folder that lies in an input folder or holds files of something other than this experiment."""
    if any(out_dir.resolve().is_relative_to(d.resolve()) for d in input_dirs):
        raise SystemExit(f"{_rel(out_dir)} belongs to the stored inputs; choose another folder.")
    marker = out_dir / "manifest.json"
    if out_dir.exists() and any(out_dir.iterdir()) and not (marker.exists() and _json(marker).get("experiment") == EXPERIMENT):
        raise SystemExit(f"{_rel(out_dir)} holds results of something else; choose another folder.")


def load_critic() -> HeldOutDetailCritic:
    """The held-out critic of ``score_cascading_heldout.py``, from the local cache."""
    return HeldOutDetailCritic.from_clip(DEFAULT_HELDOUT_MODEL, device="cpu", num_views=VIEWS, view_seed=VIEW_SEED)


# --- analysis -------------------------------------------------------------------------------------------------------

def analyze(args: argparse.Namespace, runs: Runs, critic: dict[tuple[str, str, int], dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """All checks, then the outcome; returns the JSON report and the lines that are printed."""
    seeds, lines, checks = list(args.seeds), [], {}
    departs = "" if tuple(seeds) == SEEDS else f" [NOT THE PROTOCOL: seeds {seeds}]"

    def _say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    def _check(number: int, passed: bool, text: str) -> None:
        checks[str(number)] = {"pass": bool(passed), "text": text}
        _say(f"CHECK {number} [{'PASS' if passed else 'FAIL'}] {text}")

    archives = {k: read_archive(p, num_images=OUTCOME_IMAGES) for k, p in runs.items()}
    larger = {k: read_archive(p) for k, p in runs.items() if archives[k]["distinct"] >= NUM_IMAGES}

    def _against(which: str, other: str, space: str, source: Mapping[tuple[str, str, int], dict[str, Any]] = archives, over: Sequence[int] = seeds) -> dict[str, Any]:
        return ratio([source[which, FULL, s][space] - source[which, other, s][space] for s in over])

    def _show(r: dict[str, Any]) -> str:
        return f"{r['ratio']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}], wider on {r['wider']}/{r['n']}"

    def _repeats(which: str) -> dict[str, float]:
        return {a: float(np.mean([archives[which, a, s]["repeats"] for s in seeds])) for a in ARMS}

    stored = {space: _against("stored", NO_SCORE, space, larger) for space in SPACES}
    drawn = {(a, s): read_archive(runs["stored", a, s], random_subset=True) for a in (FULL, NO_SCORE) for s in seeds}
    again = {space: ratio([drawn[FULL, s][space] - drawn[NO_SCORE, s][space] for s in seeds]) for space in SPACES}
    same = all(tuple(round(again[s][k], 2) for k in ("ratio", "ci_low", "ci_high")) == PUBLISHED[s] for s in SPACES)
    _check(0, same, f"stored archives, {NUM_IMAGES} distinct images drawn as for the published ratios: " + "; ".join(
        f"{SPACES[s]} {_show(again[s])} (published {PUBLISHED[s][0]:.2f} [{PUBLISHED[s][1]:.2f}, {PUBLISHED[s][2]:.2f}])" for s in SPACES)
           + "; taken evenly over the run: " + "; ".join(f"{SPACES[s]} {_show(stored[s])}" for s in SPACES))

    copies = {f"{a}_seed{s}": copies_in_run(args.barred_dir / a / f"seed_{s}") for a in ARMS for s in seeds}
    counts, bad = [c["barred"] for c in copies.values()], [k for k, c in copies.items() if not c["pass"]]
    _check(1, not bad, f"copies barred per run {min(counts)} to {max(counts)}, copies carried per run {min(c['carried'] for c in copies.values())} to "
           f"{max(c['carried'] for c in copies.values())}; copies among the winners of the {sum(c['checkpoints'] for c in copies.values())} stored checkpoints "
           f"{sum(c['drawn_in_checkpoints'] for c in copies.values())}" + (f"; not in order: {', '.join(bad)}" if bad else ""))

    repeats = {w: _repeats(w) for w in ("stored", "barred")}
    frequent = [archives["barred", NO_SCORE, s]["most_frequent"] for s in seeds]
    others = float(np.mean([archives["barred", NO_SCORE, s]["repeats"] - k + 1 for s, k in zip(seeds, frequent)]))
    _check(2, repeats["barred"][NO_SCORE] <= MAX_REPEATS, f"exact repeats per run without the score {repeats['barred'][NO_SCORE]:.1f}, at most {MAX_REPEATS:.0f} "
           f"allowed (stored {repeats['stored'][NO_SCORE]:.1f}); full system {repeats['barred'][FULL]:.1f} (stored {repeats['stored'][FULL]:.1f}); most frequent picture of the runs without the score "
           f"{', '.join(map(str, frequent))} times, all other repeats {others:.1f} per run")

    new = _json(args.barred_dir / "summary.json")
    differ = settings_differences(args.stored_dir, args.barred_dir, seeds)
    barred, generations = bool(new["protocol"].get("bar_elite_copies", False)), int(new["generations"])
    _check(3, generations == GENERATIONS and barred and not differ, f"summary.json says {generations} generations and bar_elite_copies {barred}; "
           + (f"{len(differ)} other settings differ from the stored runs: " + "; ".join(differ[:5]) if differ else "no other setting differs from the stored runs"))
    failed = [f"CHECK {k}" for k, c in checks.items() if not c["pass"]]
    grave = [k for k in failed if k != "CHECK 2"]
    mark = (f" [NOT VALID AS IT STANDS: {', '.join(grave)} failed]" if grave else "") + departs
    late = " [CHECK 2 failed as written; scored by the rule fixed after the runs]" if len(grave) < len(failed) else ""

    # Outcome.
    outcome: dict[str, dict[str, Any]] = {}
    for space in SPACES:
        r = _against("barred", NO_SCORE, space)
        outcome[space] = {**r, **exact_sign_flip_test(r["log_ratio"])}
    outcome["clip"]["p_holm"] = holm_adjust({"clip": outcome["clip"]["p_two_sided"]})["clip"]
    for space, head in (("dino", "PRIMARY"), ("clip", "SECOND")):
        r = outcome[space]
        holm = f", Holm {r['p_holm']:.4f} (family of one)" if space == "clip" else ""
        _say(f"{head} spacing in {SPACES[space]} space, full system over no score, copies barred, {OUTCOME_IMAGES} distinct images: {_show(r)}, "
             f"exact sign-flip p = {r['p_two_sided']:.4f}{holm}, SD of the log ratio {r['sd_log']:.3f}{mark}{late}")
    d, c = ((outcome[s]["ci_low"], outcome[s]["ci_high"]) for s in SPACES)
    verdict = decide(d, c)
    long = [s for s in seeds if all(("barred", a, s) in larger for a in (FULL, NO_SCORE))]
    few = [s for s in seeds if archives["barred", NO_SCORE, s]["repeats"] <= MAX_REPEATS]
    beside = {"at_more_images": {s: _against("barred", NO_SCORE, s, larger, long) for s in SPACES} if len(long) > 1 else None,
              "few_repeats": {s: _against("barred", NO_SCORE, s, archives, few) for s in SPACES} if len(few) > 1 else None,
              "stored": {s: _against("stored", NO_SCORE, s) for s in SPACES}}
    holds = beside["few_repeats"] is not None and beside["few_repeats"]["dino"]["ci_low"] > 1.0
    goes = verdict == "supported" and holds and not mark
    note = "; both criteria are met, the refutation counts" if verdict == "refuted" and d[0] > 1.0 else ""
    _say(f"VERDICT: {verdict}; DINOv2 {_show(outcome['dino'])}; CLIP {_show(outcome['clip'])}{note}; the word 'provisional' "
         f"{'goes' if goes else 'stays'}{mark}{late}")
    for key, text in (("at_more_images", f"{NUM_IMAGES} distinct images, seeds {long}"), ("few_repeats", f"{OUTCOME_IMAGES} distinct images, seeds {few} with at most {MAX_REPEATS:.0f} repeats"),
                      ("stored", f"{OUTCOME_IMAGES} distinct images, stored runs with copies")):
        _say(f"BESIDE, {text}: " + ("too few seeds" if beside[key] is None else "; ".join(f"{SPACES[s]} {_show(r)}" for s, r in beside[key].items())))
    pairs = [runs["barred", a, s] for a in (FULL, NO_SCORE) for s in seeds]
    once = dict(zip([(a, s) for a in (FULL, NO_SCORE) for s in seeds], spacing_distinct_in_both(pairs)))
    beside["distinct_in_both"] = {key: {s: ratio([once[FULL, q][s] - once[NO_SCORE, q][s] for q in over]) for s in SPACES} for key, over in (("all", seeds), ("few_repeats", few)) if len(over) > 1}
    for key, r in beside["distinct_in_both"].items():
        _say(f"BESIDE, {once[FULL, seeds[0]]['images']} images distinct in DINOv2 and in CLIP space (added after the outcome was read), {'all seeds' if key == 'all' else f'seeds {few}'}: "
             + "; ".join(f"{SPACES[s]} {_show(x)}, exact p = {exact_sign_flip_test(x['log_ratio'])['p_two_sided']:.4f}" for s, x in r.items()))
    predicted = all(1.1 <= outcome[s]["ratio"] <= 1.3 and outcome[s]["wider"] >= 0.9 * len(seeds) for s in SPACES)
    _say(f"Prediction (1.1 to 1.3 in both spaces, on at least nine of ten seeds): {'met' if predicted else 'not met'}")

    # Described, without a test.
    described: dict[str, Any] = {"exact_repeats": repeats, "one_view": {}, "metrics": {}, "critic": {}}
    _say("Described, exact repeats per run, stored and barred: " + "; ".join(f"{LABELS[a]} {repeats['stored'][a]:.1f} and {repeats['barred'][a]:.1f}" for a in ARMS))
    for which in ("stored", "barred"):
        described["one_view"][which] = {s: _against(which, ONE_VIEW, s) for s in SPACES}
        _say(f"Described, full system over one view, {which} runs: " + "; ".join(f"{SPACES[s]} {_show(r)}" for s, r in described["one_view"][which].items()))

    def _describe(key: str, group: str, label: str, values: dict[str, dict[str, list[float]]]) -> None:
        described[group][key], parts = values, []
        for which, v in values.items():
            parts.append(f"{which} " + ", ".join(f"{LABELS[a]} {np.mean(v[a]):.4g}" for a in ARMS)
                         + f", SD of full minus no score {np.std(np.subtract(v[FULL], v[NO_SCORE]), ddof=1):.2g}")
        _say(f"Described, {label}: " + "; ".join(parts))

    summaries = {"stored": _json(args.stored_dir / "summary.json"), "barred": new}
    for key, label in DESCRIBED.items():
        _describe(key, "metrics", label, {w: {a: [float(s["regimes"][a]["metrics"][key]["per_seed"][str(q)]) for q in seeds] for a in ARMS} for w, s in summaries.items()})
    for key, label in CRITIC.items():
        _describe(key, "critic", f"held-out critic, {label}", {w: {a: [float(critic[w, a, q][key]) for q in seeds] for a in ARMS} for w in summaries})

    return {"experiment": EXPERIMENT, "seeds": seeds, "protocol_design": not departs, "checks": checks, "failed_checks": failed, "verdict": verdict,
            "refute_below": REFUTE_BELOW, "num_images": OUTCOME_IMAGES, "outcome": outcome, "beside": beside, "provisional_goes": goes, "prediction_met": predicted, "stored_ratio": {"even": stored, "random_draw": again}, "described": described,
            "copies": copies, "settings_that_differ": differ, "archives": {"_".join(map(str, k)): a for k, a in archives.items()}}, lines


# --- command line ---------------------------------------------------------------------------------------------------

def _path(text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else REPO_ROOT / p


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stored-dir", type=_path, default=STORED_DIR, help="Runs with copies eligible.")
    p.add_argument("--barred-dir", type=_path, default=BARRED_DIR, help="Runs with --bar-elite-copies.")
    p.add_argument("--output-dir", type=_path, default=BARRED_DIR + "_analysis")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Reuse the critic's unit files whose fingerprint matches.")
    p.add_argument("--dry-run", action="store_true", help="List the inputs and what is missing; load no model, compute no outcome, write nothing.")
    args = p.parse_args(argv)
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine.")
    torch.set_num_threads(args.num_threads)
    out_dir: Path = args.output_dir
    check_output_dir(out_dir, [args.stored_dir, args.barred_dir])

    problems: list[str] = []
    runs = {k: v for which, folder in (("stored", args.stored_dir), ("barred", args.barred_dir)) for k, v in find_runs(which, folder, args.seeds, problems).items()}
    planned = 2 * len(ARMS) * len(args.seeds)
    if args.dry_run:
        print(f"plan of {EXPERIMENT}: {planned} archives, stored and barred, arms {', '.join(ARMS)}, seeds {args.seeds}"
              f"{'' if tuple(args.seeds) == SEEDS else ' (NOT the ten seeds of the protocol)'}")
        print(f"  final checkpoints on disk: stored {sum(k[0] == 'stored' for k in runs)}, barred {sum(k[0] == 'barred' for k in runs)}, {len(args.seeds) * len(ARMS)} each needed")
        print(f"  spacing at {OUTCOME_IMAGES} distinct images in DINOv2 and CLIP space; refuted below {REFUTE_BELOW}; at most {MAX_REPEATS:.0f} exact repeats without the score")
        print(f"  critic {DEFAULT_HELDOUT_MODEL} on the niche leaders, {VIEWS} views, view seed {VIEW_SEED}, {RENDER_SIZE} px, HSV")
        if not problems:
            differ = settings_differences(args.stored_dir, args.barred_dir, args.seeds)
            print(f"  settings that differ from the stored runs, apart from the bar: {'; '.join(differ) or 'none'}")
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
    settings = {"critic_model": DEFAULT_HELDOUT_MODEL, "views": VIEWS, "view_seed": VIEW_SEED, "render_size": RENDER_SIZE, "color_mode": "hsv",
                "templates": list(HELDOUT_POSITIVE_TEMPLATES), "negatives": list(HELDOUT_NEGATIVE_PROMPTS)}
    write_json_atomic(out_dir / "manifest.json", {"experiment": EXPERIMENT, "settings": settings, "archives": {"_".join(map(str, k)): _rel(v) for k, v in runs.items()}})
    paths = {k: unit_dir / f"{k[0]}_{k[1]}_seed{k[2]}.json" for k in runs}
    prints = {k: config_hash({"settings": settings, "unit": paths[k].stem, "checkpoint": file_sha256(v)}) for k, v in runs.items()}
    todo = [k for k in runs if not (paths[k].exists() and _json(paths[k]).get("fingerprint") == prints[k])]
    print(f"{len(runs) - len(todo)} units reused, {len(todo)} to compute", flush=True)
    if todo:
        t0, critic = time.perf_counter(), load_critic()
        renderer = CPPNRenderer(CPPNConfig(render_size=RENDER_SIZE, color_mode="hsv"), device="cpu")
        for i, k in enumerate(todo, 1):
            archive = archive_from_checkpoint(safe_load_checkpoint(runs[k], deserialize_genomes=False))
            result = evaluate_archive_heldout(archive, renderer, critic, render_size=RENDER_SIZE)
            write_json_atomic(paths[k], {"fingerprint": prints[k], "unit": paths[k].stem, "checkpoint": _rel(runs[k]), **result})
            print(f"[{i}/{len(todo)}] {paths[k].stem}: {result['num_niches']} niche leaders, {time.perf_counter() - t0:.0f} s", flush=True)

    report, lines = analyze(args, runs, {k: _json(v) for k, v in paths.items()})
    path = out_dir / "analysis.json"
    write_json_atomic(path, report)
    write_provenance(path, build_provenance({"settings": settings, "seeds": args.seeds, "num_images": OUTCOME_IMAGES, "inputs": [_rel(args.stored_dir), _rel(args.barred_dir)]},
                                            repo_root=REPO_ROOT, upstream={paths[k].stem: v for k, v in prints.items()}))
    first = next(i for i, text in enumerate(lines) if text.startswith("PRIMARY"))
    body = ["# Score ablation with elite copies barred", "", "## Checks", "", *(f"{t}\n" for t in lines[:first]), "## Outcome", "", *(f"{t}\n" for t in lines[first:])]
    (out_dir / "REPORT.md").write_text("\n".join(body), encoding="utf-8")
    print(f"wrote {_rel(path)} and {_rel(out_dir / 'REPORT.md')}")


if __name__ == "__main__":
    main()

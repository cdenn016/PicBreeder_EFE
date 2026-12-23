r"""Do people agree on what the evolved pictures show? A blind naming study (Paper 1, protocol 10).

Specification: section 10 of ``docs/hypotheses_2026-12-21_protocols.md`` with the paragraph "Fixed on 22 December,
before any rating". Four stages work on one folder:

``sample``  draws 100 human-bred pictures (one network from each of 100 founding roots), 100 evolved ones (ten niche leaders
            of each of the ten final Cascading archives) and 30 rewirings (of networks of 30 further roots), and 20 other
            pictures for the pilot. Writes ``pictures/<code>.webp``, ``key.json``, which ties the codes to the sources and
            stays with the author, and ``manifest.json``.
``pages``   writes one self-contained page per rater into ``send/``. The answer files go into ``answers/``.
``names``   writes ``names_to_merge.txt``. A person who has not seen the key puts names that belong together on one line and
            saves the list as ``synonyms_pilot.txt``; after the main study the same again as ``synonyms_main.txt``.
``score``   prints the checks and then the outcome; ``--pilot`` describes the pilot.

Names belong together if they fall into one group after :func:`clean_name`; 'nothing' is no group. A picture has a common name
if at least three of the $R = 5$ raters give names of one group. The outcome is the share of pictures with a common name,
human-bred minus evolved, with ten blocks of ten pictures as units on each side (a run is a block): exact two-sided
permutation test and Welch 95% interval. Refuted if the upper limit lies below 0.15, else supported if the lower limit lies
above zero. Second comes the agreement of a picture: if $n_g$ raters give a name of group $g$, it is

$$ a = \binom{R}{2}^{-1} \sum_g \binom{n_g}{2}. $$

The study is void unless at least 20% of the human-bred pictures have a common name and the share of the rewired ones is at
most half of theirs; the outcome is then described, not tested.

The archive's license forbids redistribution. Its networks are read as data only, and ``sample`` writes a ``.gitignore`` that
leaves nothing but the manifest and the analysis to git.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import math
import os
import random
import re
import sys
import unicodedata
from argparse import Namespace
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = "2"

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_human_bred_control as hb  # noqa: E402
from score_names_forced_choice import SEEDS, TREATMENT, _leaders, final_checkpoint  # noqa: E402

from efe_picbreeder.config import CPPNConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.cppn.picbreeder_archive import founding_root, read_parents  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import matched_marginal_random_genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import sample_sd, two_sample_comparison  # noqa: E402

EXPERIMENT = "naming_study"
STAGES: tuple[str, ...] = ("sample", "pages", "names", "score")
PAGE = REPO_ROOT / "scripts" / "naming_study_page.html"

# Fixed by the protocol.
SEED = 20_261_222
SOURCES: tuple[str, ...] = ("human", "evolved", "rewired")
SETS: dict[str, dict[str, int]] = {"main": {"human": 100, "evolved": 100, "rewired": 30}, "pilot": {"human": 9, "evolved": 8, "rewired": 3}}
RATERS: dict[str, int] = {"rater": 5, "pilot": 3}
SET_OF: dict[str, str] = {"rater": "main", "pilot": "pilot"}
SIZE = 384
BLOCKS = 10
MAJORITY = 3
GATE_HUMAN = 0.20
REWIRED_OF_HUMAN = 0.5  # the rewired pictures may have a common name at most this many times as often as the human-bred ones
REFUTE_BELOW = 0.15
MINUTES = 40  # for the 230 pictures of the main study

WEBP_QUALITY = 95
CHANCE_DRAWS = 1000
CODE_LETTERS = "bcdfghjkmnpqrstvwxz"  # no vowels, so that a code is never a word

INFORMATION = """\
You will see {count} pictures, one at a time. For each one, please type what the picture shows, in at most three words: a thing, a living being, a place. If you see only shapes, colors or a pattern, press "Nothing recognizable". Then say whether you would keep the picture.

Many of the pictures may show nothing recognizable. That is a full answer and as useful as a name. There are no right or wrong answers, and your first impression is what counts. Please do not use search engines or tools that describe pictures, and do not talk about the pictures with other people who take part.

This takes about {minutes} minutes. Taking part is voluntary. You may pause at any time, and you may stop at any time without giving a reason.

The page stores your answers, the seconds you spend on each picture, and your number, which is {number}. Nothing else is stored, and the page sends nothing: your answers stay on this computer until you send the saved file back yourself. They are used for research only and may be published without your name. You can have them deleted later by writing to the contact below and giving your number.

Please use a computer and not a phone, and make the window large enough to show the whole picture and the buttons. Do not use a private window: it loses your answers when it closes. The Enter key takes you to the next step. When the cursor is not in the text field, the keys Y and N answer the second question.

Your answers also stay in this browser until you remove them. To do so, open the file again and press "Start again"."""

# Shown after the last picture only, since it names a source.
CREDIT = ("Some of the pictures come from the original Picbreeder archive (Secretan et al.), provided by Akarsh Kumar and "
          "Kenneth O. Stanley, and are used here for research.")

RULES = """\
# Put names that belong together on one line with = between them. Leave every other name on its line, and leave none out.
# Judge by the words alone and treat all names alike.
# 1. Together: spellings, spelling mistakes, synonyms and words of other languages for the same thing.
# 2. Color, size, number, place and mood do not count: a red bird is a bird. Keep words that make another thing (hot dog).
# 3. The level is the word that a picture dictionary for children would print under the picture. Together: duck, owl and
#    bird; puppy, wolf and dog; shark and fish; bug, beetle and insect; butterfly and moth; boat and ship; man, woman and
#    person; oak and tree. A wider class stays apart: not bird and animal, not car and vehicle.
# 4. A part is not the whole: not eye and face, not wing and bird, not face and person.
# 5. A name of several things goes with its main thing: bird on a branch with bird, butterfly wing with wing.
# 6. The raters were asked to press a button if they see only shapes, colors or a pattern. Names that say no more than that
#    (circle, stripes, lines, waves, swirl, blur, gradient, red, pattern, abstract, no idea) go on one line with the word
#    nothing. A thing that looks so stays a name (sun, wave of the sea, eye, tunnel).
# 7. In doubt, leave the names apart."""


# --- names ----------------------------------------------------------------------------------------------------------

NOTHING = "nothing"
NO_NAME = frozenset({NOTHING, "nothing recognizable", "nothing recognisable", "none"})  # typed in place of the button
ARTICLES = frozenset({"a", "an", "the"})
UNCHANGED = frozenset("glasses sunglasses binoculars scissors pliers trousers pants shorts jeans lens series species news gas gallows chess".split())
IRREGULAR: dict[str, str] = {
    "men": "man", "women": "woman", "children": "child", "people": "person", "feet": "foot", "teeth": "tooth", "geese": "goose", "mice": "mouse",
    "leaves": "leaf", "wolves": "wolf", "knives": "knife", "shelves": "shelf", "scarves": "scarf", "halves": "half", "hooves": "hoof",
    "loaves": "loaf", "calves": "calf", "elves": "elf", "thieves": "thief", "cacti": "cactus", "octopi": "octopus",
    "lenses": "lens", "gases": "gas", "irises": "iris", "cookies": "cookie", "movies": "movie", "zombies": "zombie",
    "shoes": "shoe", "horseshoes": "horseshoe", "toes": "toe", "canoes": "canoe", "axes": "axe",
}


def singular(word: str) -> str:
    """One word in the singular by the first rule that fits; ``singular(singular(w)) == singular(w)``.

    1. ``IRREGULAR`` and ``UNCHANGED``. 2. Words of up to three letters and words in -ss, -us and -is stay.
    3. -ies becomes -y in words of five letters or more. 4. -sses, -shes, -ches, -xes, -zzes, -oes and -uses lose -es, except
    -ouses. 5. Any other -s is dropped. What rules 3 to 5 leave is looked up in ``IRREGULAR`` once more (womens, women, woman).
    What this gets wrong is put right by the person who merges the names.
    """
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word in UNCHANGED or len(word) <= 3 or word.endswith(("ss", "us", "is")) or not word.endswith("s"):
        return word
    if word.endswith("ies") and len(word) >= 5:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "shes", "ches", "xes", "zzes", "oes", "uses")) and not word.endswith("ouses"):
        word = word[:-2]
    else:
        word = word[:-1]
    return IRREGULAR.get(word, word)


def clean_name(text: str) -> str:
    """Lower case, no possessive 's, punctuation or articles, every word in the singular. An article at the end stays (letter A).

    A clean name stays as it is when cleaned again, since the exported names are when the list of synonyms is read.
    """
    text = re.sub(r"['\u2019]s\b", "", unicodedata.normalize("NFKC", text).lower())
    words = [singular(w) for w in re.sub(r"[^\w\s]|_", " ", re.sub(r"['\u2019]", "", text)).split()]
    return " ".join(w for i, w in enumerate(words) if w not in ARTICLES or i == len(words) - 1)


def read_groups(text: str) -> dict[str, str | None]:
    """Group of every name of a list of synonyms: the first name of its line, or ``None`` if the line holds 'nothing' in any wording."""
    groups: dict[str, str | None] = {}
    for line in text.splitlines():
        names = list(dict.fromkeys(filter(None, map(clean_name, line.split("="))))) if not line.lstrip().startswith("#") else []
        twice = [n for n in names if n in groups]
        if twice:
            raise SystemExit(f"the name {twice[0]!r} stands on two lines of the list of synonyms.")
        groups.update({n: None if NO_NAME.intersection(names) else names[0] for n in names})
    return groups


def group_of(name: str | None, groups: Mapping[str, str | None]) -> str | None:
    """Group of a rater's name, ``None`` for 'nothing'. A name that the list does not hold is a group of its own."""
    cleaned = NOTHING if name is None else clean_name(name)
    return None if cleaned in NO_NAME else groups.get(cleaned, cleaned)


def lines_to_merge(names: set[str], groups: Mapping[str, str | None]) -> list[str]:
    """The names in alphabetical order, one per line; a group of the pilot of which a name was given again fills one line."""
    lines = set()
    for name in names:
        fellows = sorted(n for n, g in groups.items() if name in groups and g == groups[name] and n != name)
        lines.add(" = ".join(sorted({name, *fellows})))
    return sorted(lines)


# --- statistics -----------------------------------------------------------------------------------------------------

Table = Sequence[Sequence[str | None]]  # pictures x raters: the group of a rater's name, None for 'nothing'


def _numbers(table: Table) -> np.ndarray:
    """Groups as integers ``(pictures, raters)``, -1 for 'nothing'."""
    index = {g: i for i, g in enumerate(sorted({g for row in table for g in row if g is not None}))}
    return np.array([[-1 if g is None else index[g] for g in row] for row in table], dtype=np.int64)


def _agreement(numbers: np.ndarray) -> np.ndarray:
    raters = numbers.shape[1]
    pairs = [(numbers[:, r] == numbers[:, s]) & (numbers[:, r] >= 0) for r, s in combinations(range(raters), 2)]
    return np.sum(pairs, axis=0) / len(pairs)  # (pictures,)


def pair_agreement(table: Table) -> np.ndarray:
    r"""Agreeing pairs of raters over all pairs, $\binom{R}{2}^{-1} \sum_g \binom{n_g}{2}$, per picture."""
    return _agreement(_numbers(table))


def majority(table: Table) -> np.ndarray:
    """1 for a picture on which at least ``MAJORITY`` raters give names of one group, else 0."""
    return np.array([float(max(Counter(g for g in row if g is not None).values(), default=0) >= MAJORITY) for row in table])


def chance_agreement(table: Table, draws: int = CHANCE_DRAWS) -> dict[str, float]:
    """Mean agreement if every rater's answers, 'nothing' included, are shuffled over the pictures of one source."""
    rng, numbers = np.random.default_rng(SEED), _numbers(table)
    means = [float(_agreement(rng.permuted(numbers, axis=0)).mean()) for _ in range(draws)]  # each column on its own
    return {"mean": float(np.mean(means)), "q95": float(np.quantile(means, 0.95)), "draws": draws}


def decide(lo: float, hi: float) -> str:
    """The protocol's rule for human-bred minus evolved; if both criteria are met, the refutation counts."""
    return "refuted" if hi < REFUTE_BELOW else "supported" if lo > 0 else "undecided"


def _compare(values: np.ndarray, rows: Sequence[Mapping[str, Any]], test: bool) -> dict[str, Any]:
    """Human-bred against evolved by block means, with test and interval or, for a void study, described only."""
    means = {}
    for source in ("human", "evolved"):
        blocks: dict[int, list[float]] = {}
        for value, row in zip(values, rows):
            if row["source"] == source:
                blocks.setdefault(int(row["block"]), []).append(float(value))
        means[source] = [float(np.mean(blocks[b])) for b in sorted(blocks)]
    a, b = means["human"], means["evolved"]
    if test:
        return {**two_sample_comparison(a, b), "blocks": means}
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "sd_a": sample_sd(a), "sd_b": sample_sd(b),
            "mean_diff": float(np.mean(a) - np.mean(b)), "blocks": means}


def _text(c: Mapping[str, Any]) -> str:
    out = f"human-bred {c['mean_a']:.3f} (SD of blocks {c['sd_a']:.3f}), evolved {c['mean_b']:.3f} ({c['sd_b']:.3f}), difference {c['mean_diff']:+.3f}"
    if "ci_low" in c:
        out += f", 95% interval {c['ci_low']:+.3f} to {c['ci_high']:+.3f}, exact p = {c['p_two_sided']:.4g} over {c['num_splits']:,} splits"
    return out


def describe(rows: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]], groups: Mapping[str, str | None]) -> dict[str, dict[str, Any]]:
    """Per source: agreement, chance level, share of 'nothing', answers to the second question and seconds per picture."""
    given = [{a["code"]: a for a in doc["answers"]} for doc in answers]
    out = {}
    for source in SOURCES:
        codes = [r["code"] for r in rows if r["source"] == source]
        table = [[group_of(g[c]["name"], groups) for g in given] for c in codes]
        cells = [g[c] for c in codes for g in given]
        out[source] = {
            "pictures": len(codes), "agreement": float(pair_agreement(table).mean()), "majority": float(majority(table).mean()),
            "chance_agreement": chance_agreement(table), "nothing": float(np.mean([g is None for row in table for g in row])),
            "would_keep": float(np.mean([a["keep"] for a in cells])), "median_seconds": float(np.median([a["seconds"] for a in cells])),
        }
    return out


def _described_lines(described: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return [f"DESCRIBED {s}: {d['pictures']} pictures, agreement of pairs {d['agreement']:.3f} (names shuffled over the pictures {d['chance_agreement']['mean']:.3f}, "
            f"95% of draws below {d['chance_agreement']['q95']:.3f}), a name from {MAJORITY} raters {d['majority']:.0%}, 'nothing' {d['nothing']:.0%}, "
            f"would keep {d['would_keep']:.0%}, median {d['median_seconds']:.1f} seconds per picture" for s, d in described.items()]


def analyze(rows: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]], main_groups: Mapping[str, str | None],
            pilot_groups: Mapping[str, str | None]) -> tuple[dict[str, Any], list[str]]:
    """Checks, outcome and descriptions of the main study, in the order in which they are printed."""
    given = [{a["code"]: a["name"] for a in doc["answers"]} for doc in answers]

    def _outcome(groups: Mapping[str, str | None], test: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        table = [[group_of(g[r["code"]], groups) for g in given] for r in rows]
        return _compare(majority(table), rows, test), _compare(pair_agreement(table), rows, test)

    described = describe(rows, answers, main_groups)
    human, rewired = described["human"]["majority"], described["rewired"]["majority"]
    passed = human >= GATE_HUMAN - 1e-9 and rewired <= REWIRED_OF_HUMAN * human + 1e-9
    primary, second = _outcome(main_groups, passed)
    pilot_primary, pilot_second = _outcome(pilot_groups, passed)
    as_nothing = sorted(n for n, g in main_groups.items() if g is None and n not in NO_NAME)
    unmerged, _ = _outcome({}, passed)
    unmerged_but_nothing, _ = _outcome({n: None for n in as_nothing}, passed)
    departs = [] if len(answers) == RATERS["rater"] else [f"{len(answers)} raters instead of {RATERS['rater']}"]
    mark = f" [NOT THE PROTOCOL: {'; '.join(departs)}]" if departs else ""
    verdict = decide(primary["ci_low"], primary["ci_high"]) if passed else "void"
    how = "" if passed else " (described, not tested)"
    lines = [
        f"CHECK 1 [PASS] {len(answers)} raters answered all {len(rows)} pictures{mark}",
        f"CHECK 2 [{'PASS' if passed else 'FAIL'}] a common name from {MAJORITY} raters: {human:.0%} of the human-bred pictures (at least {GATE_HUMAN:.0%} needed), "
        f"{rewired:.0%} of the rewired ones (at most {REWIRED_OF_HUMAN * human:.0%} allowed, {REWIRED_OF_HUMAN} times the human-bred share)",
        f"PRIMARY{how} share of pictures with a common name from {MAJORITY} raters: {_text(primary)}{mark}",
        f"VERDICT {verdict}" + (f" (refuted below {REFUTE_BELOW} at the upper limit, supported above zero at the lower one)" if passed else ": the gate failed") + mark,
        f"SECOND{how} share of rater pairs that agree on a name: {_text(second)}{mark}",
        f"WITH THE PILOT'S LIST ALONE{how} pictures with a common name: {_text(pilot_primary)}",
        f"WITH THE PILOT'S LIST ALONE{how} rater pairs: {_text(pilot_second)}",
        f"WITHOUT ANY MERGING{how} pictures with a common name, only the clean-up applied: {_text(unmerged)}",
        f"WITHOUT ANY MERGING{how} pictures with a common name, but the names that the main list files under nothing still count as nothing: {_text(unmerged_but_nothing)}",
        f"COUNTED AS NOTHING: {', '.join(as_nothing) or 'no name of the list'}",
        "LIMIT every picture is drawn with the color mapping of its origin, so that human-bred and evolved pictures differ in color by construction; the rewired ones share the mapping of the human-bred ones",
        *_described_lines(described),
    ]
    if passed and primary["ci_low"] > 0 and primary["ci_high"] < REFUTE_BELOW:
        lines.insert(4, f"NOTE both criteria are met; the refutation counts, and the size of the difference is {primary['mean_diff']:+.3f}")
    members: dict[str | None, set[str | None]] = {}
    for name, group in pilot_groups.items():
        if name in main_groups:
            members.setdefault(group, set()).add(main_groups[name])
    split = sorted(str(g) for g, now in members.items() if len(now) > 1)
    if split:
        lines.append(f"NOTE groups of the pilot's list that the main list divides: {', '.join(split)}")
    result = {"experiment": EXPERIMENT, "verdict": verdict, "raters": len(answers), "departures": departs, "gate": {"human": human, "rewired": rewired, "pass": passed},
              "primary": primary, "second": second, "pilot_list": {"primary": pilot_primary, "second": pilot_second}, "without_merging": unmerged,
              "without_merging_but_nothing": unmerged_but_nothing, "counted_as_nothing": as_nothing,
              "described": described, "pilot_groups_divided": split}
    return result, lines


# --- sample ---------------------------------------------------------------------------------------------------------

def draw_pixels(genome: Genome, renderer: CPPNRenderer, size: int) -> np.ndarray:
    """A picture as bytes ``(size, size, 3)``; every source passes through here."""
    image = renderer.render_batch([genome], render_size=size)[0]  # (3, H, W)
    return (image * 255.0).round().byte().permute(1, 2, 0).numpy()


class Drawn:
    """The pictures taken so far. A picture that equals an earlier one pixel by pixel is not taken again."""

    def __init__(self) -> None:
        self.pictures: list[dict[str, Any]] = []
        self.seen: set[str] = set()
        self.skipped: Counter[str] = Counter()

    def take(self, pixels: np.ndarray, **record: Any) -> bool:
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        if digest in self.seen:
            self.skipped[f"{record['source']}, equal to another picture"] += 1
            return False
        self.seen.add(digest)
        self.pictures.append({**record, "pixels": pixels})
        return True


def draw_human_bred(args: Namespace, drawn: Drawn) -> dict[str, int]:
    """Human-bred pictures and rewirings, one network per founding root, in the order human-bred, rewired, and the pilot's."""
    renderer = CPPNRenderer(load_config(REPO_ROOT / hb.BASE_CONFIG).cppn, device="cpu")
    cfg, data, parents = renderer.cfg, hb.load_archive(args, renderer.cfg), read_parents(args.metadata)
    excluded = {k for found in data["released"].values() for k in found}
    members: dict[str, list[str]] = {}
    for name in data["archive"]:
        if name not in excluded:
            members.setdefault(founding_root(name, parents), []).append(name)
    roots = iter(hb.draw_order(members, SEED)[:len(members)])  # the first round: one random network of every root
    for which, plan in SETS.items():
        for source in ("human", "rewired"):
            blocks = [i % BLOCKS for i in range(plan[source])]
            random.Random(f"{EXPERIMENT}|{SEED}|blocks").shuffle(blocks)
            left = plan[source]
            while left:
                root, name = next(roots, (None, None))
                if name is None:
                    raise SystemExit(f"the {len(members)} founding roots do not suffice.")
                genome = data["archive"][name]
                pixels = draw_pixels(genome, renderer, SIZE)
                if (pixels == pixels[0, 0]).all():
                    drawn.skipped[f"{source}, constant"] += 1
                    continue
                if source == "rewired":
                    rng = random.Random(f"{EXPERIMENT}|{SEED}|rewired|{name}")
                    graph, record = hb.draw_usable(lambda info: matched_marginal_random_genome(genome, cfg, rng, shuffle_biases=True, swap_fallback=True, info=info), renderer, SIZE)
                    drawn.skipped.update({f"rewirings drawn again, {k}": record[k] for k in ("constant", "roundoff", "not_placed") if record[k]})
                    if graph is None:
                        drawn.skipped["rewired, no usable rewiring"] += 1
                        continue
                    pixels = draw_pixels(graph, renderer, SIZE)
                block = blocks[left - 1] if (which, source) == ("main", "human") else None
                left -= drawn.take(pixels, set=which, source=source, block=block, network=name, root=root)
    return {"networks": len(data["archive"]), "founding roots": len(members)}


def run_files(run_dir: Path) -> dict[int, tuple[Path, Path]]:
    """Final checkpoint and configuration of every Cascading run."""
    arms = {seed: run_dir / f"seed_{seed}" / TREATMENT for seed in SEEDS}
    return {seed: (final_checkpoint(arm), arm / "config.json") for seed, arm in arms.items()}


def draw_evolved(args: Namespace, drawn: Drawn) -> dict[str, int]:
    """Niche leaders, the same number from every run, and the pilot's from as many different runs."""
    rng = random.Random(f"{EXPERIMENT}|{SEED}|evolved")
    per_run, extra = divmod(SETS["main"]["evolved"], len(SEEDS))
    if extra:
        raise SystemExit("the evolved pictures do not divide evenly over the runs.")
    pilot_runs = set(rng.sample(SEEDS, SETS["pilot"]["evolved"]))
    total = 0
    for seed, (checkpoint, config) in run_files(args.run_dir).items():
        renderer = CPPNRenderer(CPPNConfig(**hb._json(config)["cppn"]), device="cpu")
        leaders = list(zip(*_leaders(checkpoint)))
        total += len(leaders)
        rng.shuffle(leaders)
        wanted = ["main"] * per_run + ["pilot"] * (seed in pilot_runs)
        for niche, genome in leaders:
            if wanted and drawn.take(draw_pixels(genome, renderer, SIZE), set=wanted[0], source="evolved", block=seed if wanted[0] == "main" else None, run=seed, niche=niche):
                wanted.pop(0)
        if wanted:
            raise SystemExit(f"run {seed} has too few different niche leaders.")
    return {"niche leaders": total}


def picture_bytes(pixels: np.ndarray) -> bytes:
    """A picture as WebP without metadata, coded alike for all sources."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "webp", quality=WEBP_QUALITY)
    return buffer.getvalue()


def write_sample(out: Path, pictures: Sequence[Mapping[str, Any]], settings: Mapping[str, Any], inputs: Mapping[str, str]) -> None:
    """Give every picture a random code and write pictures, key, manifest and ``.gitignore``.

    The codes must not follow from the seed: this script is public, and a rater could then read the source of every picture.
    """
    rng = random.SystemRandom()
    codes: list[str] = []
    while len(codes) < len(pictures):
        code = "".join(rng.choices(CODE_LETTERS, k=6))
        codes += [code] * (code not in codes)
    rows = [{"code": c, **{k: v for k, v in p.items() if k != "pixels"}} for c, p in zip(codes, pictures)]
    pixels = {c: p["pixels"] for c, p in zip(codes, pictures)}
    rows.sort(key=lambda r: r["code"])
    folder = out / "pictures"
    folder.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("\n".join([
        "# Pictures of the human archive, whose license forbids redistribution, and answers of people.",
        "*", "!.gitignore", "!manifest.json", "!analysis.json", "!analysis.json.provenance.json", "!REPORT.md", ""]), encoding="utf-8")
    counts = Counter(f"{r['set']}, {r['source']}" for r in rows)
    write_json_atomic(out / "manifest.json", {
        "experiment": EXPERIMENT, "settings": settings, "inputs": inputs, "pictures": dict(sorted(counts.items())),
        "provenance": build_provenance(settings, repo_root=REPO_ROOT, upstream=dict(inputs))})
    for old in folder.glob("*.webp"):  # of an earlier sample without pages
        old.unlink()
    for row in rows:
        (folder / f"{row['code']}.webp").write_bytes(picture_bytes(pixels[row["code"]]))
    write_json_atomic(out / "key.json", {"study": config_hash(rows)[:10], "pictures": rows})


def sample_problems(args: Namespace) -> list[str]:
    needed = [args.genomes, args.metadata, *(args.released_dir / f"{n}.zip" for n in hb.GENOMES)]
    problems = [f"missing: {p}" for p in needed if not p.exists()]
    try:
        problems += [f"missing: {c}" for _, c in run_files(args.run_dir).values() if not c.exists()]
    except FileNotFoundError as error:
        problems.append(f"missing: {error}")
    return problems


def sample_stage(args: Namespace) -> None:
    out: Path = args.output_dir
    problems = sample_problems(args)
    if (out / "pages.json").exists() or any((out / "answers").glob("*.json")):
        problems.append(f"{out} has pages or answers; its sample is not replaced")
    if args.dry_run:
        for which, plan in SETS.items():
            print(f"  {which}: " + ", ".join(f"{n} {k}" for k, n in plan.items()))
        print(f"  {SIZE} pixels, WebP quality {WEBP_QUALITY}, seed {SEED}, {len(SEEDS)} runs")
        _ready(problems)
        return
    if problems:
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))
    drawn = Drawn()
    counts = {**draw_human_bred(args, drawn), **draw_evolved(args, drawn)}
    inputs = {p.name: file_sha256(p) for p in (args.genomes, args.metadata)}
    for seed, files in run_files(args.run_dir).items():
        inputs.update({f"seed_{seed}/{p.name}": file_sha256(p) for p in files})
    settings = {"seed": SEED, "sets": SETS, "blocks": BLOCKS, "size": SIZE, "webp_quality": WEBP_QUALITY, "runs": list(SEEDS), "arm": TREATMENT,
                "human_config": hb.BASE_CONFIG, "available": counts, "drawn_again": dict(sorted(drawn.skipped.items()))}
    write_sample(out, drawn.pictures, settings, inputs)
    print(f"[sample] {len(drawn.pictures)} pictures in {out}; " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + "; left out: " + (", ".join(f"{k} {v}" for k, v in sorted(drawn.skipped.items())) or "none"))


# --- pages ----------------------------------------------------------------------------------------------------------

def paragraphs(text: str) -> str:
    """Plain text as HTML, a paragraph after every empty line."""
    return "\n  ".join(f"<p>{html.escape(p.strip(), quote=False).replace(chr(10), '<br>')}</p>" for p in re.split(r"\n\s*\n", text.strip()))


def build_page(kind: str, number: int, codes: Sequence[str], study: str, contact: str, information: str | None, folder: Path) -> str:
    """The page of one rater, with the pictures in an order fixed by the seed, the kind of rater and the number."""
    order = sorted(codes)
    random.Random(f"{EXPERIMENT}|{SEED}|order|{kind}|{number}").shuffle(order)
    data = {"study": study, "kind": kind, "rater": number,
            "pictures": [{"code": c, "data": base64.b64encode((folder / f"{c}.webp").read_bytes()).decode("ascii")} for c in order]}
    minutes = 5 * math.ceil(MINUTES * len(order) / 230 / 5)
    text = information if information is not None else INFORMATION.format(count=len(order), minutes=minutes, number=number)
    parts = {"INFORMATION": paragraphs(text), "CONTACT": html.escape(contact, quote=False), "DATA": json.dumps(data).replace("<", "\\u003c"),
             "CREDIT": base64.b64encode(CREDIT.encode("ascii")).decode("ascii")}
    return re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], PAGE.read_text(encoding="utf-8"))


def pages_stage(args: Namespace) -> None:
    out: Path = args.output_dir
    if not args.contact or not args.contact.strip():
        raise SystemExit("--contact is needed: the raters must know whom to ask.")
    if args.raters < MAJORITY or args.pilot_raters < 2:
        raise SystemExit(f"--raters must be at least {MAJORITY} and --pilot-raters at least 2.")
    problems = [f"missing: {p}" for p in (out / "key.json", args.information) if p is not None and not p.exists()]
    if any((out / "answers").glob("*.json")):
        problems.append(f"{out / 'answers'} holds answers to the pages that exist; they are not replaced")
    numbers = {"rater": args.raters, "pilot": args.pilot_raters}
    if args.dry_run:
        print("  " + ", ".join(f"{n} pages {k}" for k, n in numbers.items()) + ("" if numbers == RATERS else f"; NOT THE PROTOCOL, which has {RATERS}"))
        _ready(problems)
        return
    if problems:
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))
    key = hb._json(out / "key.json")
    information = args.information.read_text(encoding="utf-8") if args.information else None
    send = out / "send"
    send.mkdir(exist_ok=True)
    for old in send.glob("*.html"):
        old.unlink()
    for kind, number in numbers.items():
        codes = [r["code"] for r in key["pictures"] if r["set"] == SET_OF[kind]]
        for i in range(1, number + 1):
            (send / f"{kind}_{i}.html").write_text(build_page(kind, i, codes, key["study"], args.contact, information, out / "pictures"), encoding="utf-8", newline="\n")
    write_json_atomic(out / "pages.json", {"study": key["study"], **numbers})
    size = max(p.stat().st_size for p in send.glob("*.html")) / 1e6
    print(f"[pages] {sum(numbers.values())} pages in {send}, up to {size:.1f} MB each; the answer files go into {out / 'answers'}")


# --- answers, names and score ---------------------------------------------------------------------------------------

def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def read_answers(out: Path, kind: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pictures of a study and the answers of all its raters; stops unless every rater answered every picture."""
    for name in ("key.json", "pages.json"):
        if not (out / name).exists():
            raise SystemExit(f"{out / name} is missing; run the stages sample and pages first.")
    key, pages = hb._json(out / "key.json"), hb._json(out / "pages.json")
    rows = [r for r in key["pictures"] if r["set"] == SET_OF[kind]]
    docs: dict[int, dict[str, Any]] = {}
    problems = []
    for path in sorted((out / "answers").glob("*.json")):
        doc = hb._json(path)
        if not isinstance(doc, dict) or doc.get("study") != key["study"]:
            raise SystemExit(f"{path.name} belongs to another study.")
        if doc["kind"] != kind:
            continue
        if doc["rater"] in docs:
            raise SystemExit(f"there are two files of {kind} {doc['rater']}; keep the one that counts.")
        docs[doc["rater"]] = doc
        codes = [a["code"] for a in doc["answers"]]
        if len(codes) < len(rows):
            problems.append(f"{kind} {doc['rater']} answered {len(codes)} of {len(rows)} pictures")
        elif sorted(codes) != sorted(r["code"] for r in rows):
            problems.append(f"{kind} {doc['rater']} answered other pictures")
        bad = [a["code"] for a in doc["answers"] if not isinstance(a["keep"], bool) or not _number(a["seconds"])
               or not (a["name"] is None or isinstance(a["name"], str) and clean_name(a["name"]))]
        if bad:
            problems.append(f"{kind} {doc['rater']}: unusable answers to {', '.join(bad[:5])}")
    expected = range(1, pages[kind] + 1)
    problems += [f"no answers of {kind} {i}" for i in expected if i not in docs] + [f"unexpected {kind} {i}" for i in docs if i not in expected]
    if problems:
        raise SystemExit("the answers are not complete:\n  " + "\n  ".join(problems))
    return rows, [docs[i] for i in expected]


def given_names(answers: Sequence[Mapping[str, Any]]) -> set[str]:
    return {clean_name(a["name"]) for doc in answers for a in doc["answers"] if a["name"] is not None} - NO_NAME


def _groups(path: Path) -> dict[str, str | None]:
    if not path.exists():
        raise SystemExit(f"{path} is missing: group the names of names_to_merge.txt and save the list under this name.")
    return read_groups(path.read_text(encoding="utf-8-sig"))


def names_stage(args: Namespace) -> None:
    """Export the names once for the pilot and, when the pilot's list exists, once for the main study."""
    out: Path = args.output_dir
    target, pilot_list, main_list = (out / n for n in ("names_to_merge.txt", "synonyms_pilot.txt", "synonyms_main.txt"))
    if main_list.exists():
        raise SystemExit(f"{main_list.name} exists: the list is closed.")
    kind = "rater" if pilot_list.exists() else "pilot"
    head = f"# Names of the {SET_OF[kind]} study. Save the grouped list as {(main_list if kind == 'rater' else pilot_list).name}."
    if target.exists() and target.read_text(encoding="utf-8").startswith(head):
        raise SystemExit(f"{target.name} holds the names of the {SET_OF[kind]} study already; they are exported once.")
    _, answers = read_answers(out, kind)
    lines = lines_to_merge(given_names(answers), _groups(pilot_list) if kind == "rater" else {})
    if args.dry_run:
        print(f"  {len(lines)} lines for the {SET_OF[kind]} study")
        _ready([])
        return
    target.write_text("\n".join([head, RULES, *lines, ""]), encoding="utf-8")
    print(f"[names] {len(lines)} lines in {target}")


def score_stage(args: Namespace) -> None:
    out: Path = args.output_dir
    kind = "pilot" if args.pilot else "rater"
    rows, answers = read_answers(out, kind)
    pilot_groups = _groups(out / "synonyms_pilot.txt")
    main_groups = pilot_groups if args.pilot else _groups(out / "synonyms_main.txt")
    absent = sorted(given_names(answers) - main_groups.keys()) if not args.pilot else []
    if absent:
        raise SystemExit(f"synonyms_main.txt is not complete; it lacks: {', '.join(absent)}")
    if args.dry_run:
        print(f"  {len(answers)} raters, {len(rows)} pictures, answers complete, lists present; no score is shown")
        _ready([])
        return
    if args.pilot:
        seconds = [a["seconds"] for doc in answers for a in doc["answers"]]
        mean = float(np.mean(seconds))
        print(f"PILOT, described only: {len(answers)} raters, {len(rows)} pictures, mean {mean:.1f} seconds per picture (median {np.median(seconds):.1f}), "
              f"which makes {mean * sum(SETS['main'].values()) / 60:.0f} minutes for the main study")
        print("\n".join(_described_lines(describe(rows, answers, pilot_groups))))
        return
    result, lines = analyze(rows, answers, main_groups, pilot_groups)
    print("\n".join(lines))
    target = out / "analysis.json"
    write_json_atomic(target, result)
    inputs = [out / "key.json", out / "synonyms_pilot.txt", out / "synonyms_main.txt", *sorted((out / "answers").glob("*.json"))]
    write_provenance(target, build_provenance({"experiment": EXPERIMENT, "seed": SEED, "chance_draws": CHANCE_DRAWS, "refute_below": REFUTE_BELOW, "gate": [GATE_HUMAN, REWIRED_OF_HUMAN]},
                                              repo_root=REPO_ROOT, upstream={p.name: file_sha256(p) for p in inputs}))
    body = ["# Do people agree on what the pictures show?", "", "## Checks", "", *(f"{t}\n" for t in lines[:2]), "## Outcome", "", *(f"{t}\n" for t in lines[2:])]
    (out / "REPORT.md").write_text("\n".join(body), encoding="utf-8")
    print(f"wrote {target} and {out / 'REPORT.md'}")


# --- command line ---------------------------------------------------------------------------------------------------

def _ready(problems: Sequence[str]) -> None:
    for text in problems:
        print(f"  problem: {text}")
    print(f"READY: {f'no, {len(problems)} problems' if problems else 'yes'}")


def check_output_dir(out: Path, inputs: Sequence[Path]) -> None:
    """Refuse a folder that lies in an input folder or holds files of something else."""
    if any(out.resolve().is_relative_to(d.resolve()) for d in inputs):
        raise SystemExit(f"{out} belongs to the stored inputs; choose another folder.")
    marker = out / "manifest.json"
    if out.exists() and any(out.iterdir()) and not (marker.exists() and hb._json(marker).get("experiment") == EXPERIMENT):
        raise SystemExit(f"{out} holds something else; choose another folder.")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--output-dir", type=hb._path, default="outputs/paper1/naming_study")
    p.add_argument("--dry-run", action="store_true", help="Check the inputs and print the plan; write nothing and show no score.")
    p.add_argument("--genomes", type=hb._path, default="data/picbreeder_human_archive/genomes.json.gz")
    p.add_argument("--metadata", type=hb._path, default=None, help="Default: archive_metadata.json beside the genomes.")
    p.add_argument("--released-dir", type=hb._path, default="data/external/kumar2025_fer_picbreeder_genomes")
    p.add_argument("--run-dir", type=hb._path, default="outputs/paper1/phase12_cascading_10seed")
    p.add_argument("--contact", help="pages: whom the raters may ask; shown in the introduction and at the end.")
    p.add_argument("--information", type=hb._path, default=None, help="pages: plain text that replaces the introduction, for example of an ethics board.")
    p.add_argument("--raters", type=int, default=RATERS["rater"])
    p.add_argument("--pilot-raters", type=int, default=RATERS["pilot"])
    p.add_argument("--pilot", action="store_true", help="score: describe the pilot instead of the main study.")
    args = p.parse_args(argv)
    args.metadata = args.metadata or args.genomes.with_name("archive_metadata.json")
    torch.set_num_threads(2)
    check_output_dir(args.output_dir, [args.genomes.parent, args.released_dir, args.run_dir])
    if args.dry_run:
        print(f"plan of {EXPERIMENT}, stage {args.stage}, folder {args.output_dir}")
    {"sample": sample_stage, "pages": pages_stage, "names": names_stage, "score": score_stage}[args.stage](args)


if __name__ == "__main__":
    main()

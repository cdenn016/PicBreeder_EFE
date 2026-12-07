"""Domain-neutral atomic lexicon and target-trigger disjointness screener for Track 2.

Implements the Track-2 Anti-Mad-Libs Lexicon Disjointness guard from
``00_MASTER_RESEARCH_PLAN.md`` (§2.3, §5.1–5.3) and
``05_substrates_and_cpu_feasibility.md`` (§2.3):

1. Curates ~370 grounded, domain-neutral English atomic primitives cleanly
   partitioned into five typed slots:
     - ``ENTITIES``: concrete nouns, actors, objects, and phenomena
     - ``PROPERTIES``: physical, structural, sensory, and abstract adjectives
     - ``PROCESSES``: transitive and intransitive relational verbs with exact
       morphological forms (base, 3rd-person singular, gerund)
     - ``RELATIONS``: causal, spatial, contrastive, comparative, and temporal
       connectives tagged by grammatical frame (``link_pp``, ``link_vp``,
       ``clause_join``)
     - ``CONTEXTS``: neutral framing settings and environments
2. Provides ``screen_lexicon_against_targets(lexicon, target_trigger_tokens)``
   performing exact, inflectional/derivational stem, and guarded prefix
   filtering so ZERO surviving leaf primitive overlaps any target SAE
   feature's top-activating trigger lemmas.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence


class LexiconSlot(str, Enum):
    """Typed grammatical slots in the Track-2 atomic primitive bank."""

    ENTITIES = "ENTITIES"
    PROPERTIES = "PROPERTIES"
    PROCESSES = "PROCESSES"
    RELATIONS = "RELATIONS"
    CONTEXTS = "CONTEXTS"


# Pure English function/stop words excluded when checking content-lemma overlap
# inside multi-word relational connectives (e.g. "in tension with" -> {"tension"}).
FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "nor", "but", "yet", "so", "for",
        "in", "on", "at", "to", "of", "by", "as", "up", "off", "out",
        "into", "onto", "from", "with", "within", "without", "over", "under",
        "near", "along", "across", "through", "between", "around", "about",
        "after", "before", "until", "while", "when", "where", "whereas",
        "although", "though", "because", "since", "unless", "whenever",
        "even", "that", "this", "these", "those", "than", "then", "rather",
        "more", "most", "less", "very", "just", "only", "still", "also",
        "is", "are", "was", "were", "be", "been", "being", "has", "have",
        "had", "does", "do", "did", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must", "not", "no", "it", "its", "itself",
        "they", "them", "their", "one", "two", "each", "both", "some", "any",
        "all", "such", "other", "same", "own", "there", "here", "how", "what",
        "which", "who", "whom", "whose", "why",
    }
)

_TOKEN_CLEAN_RE = re.compile(r"[A-Za-z]+")

# Irregular inflection lookup for accurate lemmatization/stemming
_IRREGULAR_LEMMAS: dict[str, str] = {
    "ran": "run",
    "running": "run",
    "spun": "spin",
    "spinning": "spin",
    "split": "split",
    "splitting": "split",
    "bent": "bend",
    "bound": "bind",
    "broke": "break",
    "broken": "break",
    "built": "build",
    "caught": "catch",
    "drawn": "draw",
    "drew": "draw",
    "driven": "drive",
    "drove": "drive",
    "fallen": "fall",
    "fell": "fall",
    "fed": "feed",
    "felt": "feel",
    "found": "find",
    "flew": "fly",
    "flown": "fly",
    "frozen": "freeze",
    "froze": "freeze",
    "grew": "grow",
    "grown": "grow",
    "held": "hold",
    "hidden": "hide",
    "kept": "keep",
    "led": "lead",
    "lit": "light",
    "lost": "lose",
    "meant": "mean",
    "met": "meet",
    "risen": "rise",
    "rose": "rise",
    "shaken": "shake",
    "shook": "shake",
    "shone": "shine",
    "shrank": "shrink",
    "shrunk": "shrink",
    "sank": "sink",
    "sunk": "sink",
    "slid": "slide",
    "spent": "spend",
    "spread": "spread",
    "stood": "stand",
    "struck": "strike",
    "swept": "sweep",
    "swollen": "swell",
    "taken": "take",
    "took": "take",
    "torn": "tear",
    "tore": "tear",
    "thrown": "throw",
    "threw": "throw",
    "woven": "weave",
    "wove": "weave",
    "wound": "wind",
    "worn": "wear",
    "wore": "wear",
    "written": "write",
    "wrote": "write",
    "vortices": "vortex",
    "matrices": "matrix",
    "indices": "index",
    "vertices": "vertex",
    "axes": "axis",
    "strata": "stratum",
    "spectra": "spectrum",
    "nuclei": "nucleus",
    "radii": "radius",
    "foci": "focus",
    "loci": "locus",
    "media": "medium",
    "criteria": "criterion",
    "phenomena": "phenomenon",
    "leaves": "leaf",
    "sheaves": "sheaf",
    "halves": "half",
    "shelves": "shelf",
    "wolves": "wolf",
    "waves": "wave",
    "lenses": "lens",
    "pulses": "pulse",
    "meshes": "mesh",
    "brushes": "brush",
    "arches": "arch",
    "branches": "branch",
    "trenches": "trench",
    "marshes": "marsh",
    "ridges": "ridge",
    "bridges": "bridge",
    "ledges": "ledge",
    "wedges": "wedge",
    "hinges": "hinge",
    "fringes": "fringe",
    "sponges": "sponge",
    "gauges": "gauge",
    "cages": "cage",
    "stages": "stage",
}

# Ordered longest-first derivational/inflectional suffix rules (minimum remaining stem len = 4,
# except basic plural/inflection where min stem len = 3).
_INFLECTION_SUFFIXES: tuple[tuple[str, str, int], ...] = (
    ("ies", "y", 3),
    ("ied", "y", 3),
    ("ches", "ch", 3),
    ("shes", "sh", 3),
    ("xes", "x", 3),
    ("zes", "z", 3),
    ("sses", "ss", 3),
    ("ing", "", 3),
    ("ed", "", 3),
    ("es", "", 3),
    ("s", "", 3),
)

_DERIVATIONAL_SUFFIXES: tuple[tuple[str, str, int], ...] = (
    ("ization", "", 4),
    ("isation", "", 4),
    ("ational", "", 4),
    ("fulness", "", 4),
    ("iveness", "", 4),
    ("ousness", "", 4),
    ("ability", "", 4),
    ("ibility", "", 4),
    ("ations", "", 4),
    ("ation", "", 4),
    ("ition", "", 4),
    ("ments", "", 4),
    ("ities", "", 4),
    ("izing", "", 4),
    ("ising", "", 4),
    ("ified", "", 4),
    ("ifying", "", 4),
    ("atory", "", 4),
    ("ative", "", 4),
    ("ically", "", 4),
    ("ical", "", 4),
    ("ment", "", 4),
    ("ness", "", 4),
    ("tion", "", 4),
    ("sion", "", 4),
    ("ance", "", 4),
    ("ence", "", 4),
    ("able", "", 4),
    ("ible", "", 4),
    ("less", "", 4),
    ("ious", "", 4),
    ("eous", "", 4),
    ("ular", "", 4),
    ("ize", "", 4),
    ("ise", "", 4),
    ("ify", "", 4),
    ("ity", "", 4),
    ("ive", "", 4),
    ("ous", "", 4),
    ("ful", "", 4),
    ("ant", "", 4),
    ("ent", "", 4),
    ("ary", "", 4),
    ("ory", "", 4),
    ("ism", "", 4),
    ("ist", "", 4),
    ("ing", "", 4),
    ("ial", "", 4),
    ("ic", "", 4),
    ("al", "", 4),
    ("ly", "", 4),
    ("er", "", 4),
    ("or", "", 4),
    ("ed", "", 4),
)


def normalize_raw_token(raw: str) -> list[str]:
    """Extract lowercase alphabetic words from a raw string or BPE/SentencePiece token."""
    cleaned = str(raw).replace("▁", " ").replace("Ġ", " ").replace("Ċ", " ")
    return [m.group(0).lower() for m in _TOKEN_CLEAN_RE.finditer(cleaned)]


def _undouble_trailing(stem: str) -> str:
    """Reduce doubled final consonant after stripping -ing/-ed/-er (e.g. 'runn' -> 'run')."""
    if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] in "bdfglmnprtz":
        return stem[:-1]
    return stem


def stem_word(word: str) -> str:
    """Deterministic zero-dependency English stemmer for lemma disjointness screening."""
    w = word.strip().lower()
    if not w:
        return ""
    if w in _IRREGULAR_LEMMAS:
        w = _IRREGULAR_LEMMAS[w]
    if len(w) <= 3:
        return w

    # First strip basic inflections cleanly
    for suf, repl, min_len in _INFLECTION_SUFFIXES:
        if suf == "s" and w.endswith(("ss", "us", "is")):
            continue
        if w.endswith(suf) and len(w) - len(suf) + len(repl) >= min_len:
            cand = w[: len(w) - len(suf)] + repl
            if suf in ("ing", "ed"):
                cand = _undouble_trailing(cand)
            w = cand
            break

    # Strip up to two layers of derivational suffixes (e.g., "stabilization" -> "stabil")
    for _ in range(2):
        changed = False
        for suf, repl, min_len in _DERIVATIONAL_SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) + len(repl) >= min_len:
                cand = w[: len(w) - len(suf)] + repl
                if suf in ("ing", "ed", "er"):
                    cand = _undouble_trailing(cand)
                w = cand
                changed = True
                break
        if not changed:
            break

    # Normalize trailing silent 'e' on stems of length >= 5 so 'stabilize'/'stable'/'stability'
    # and 'oscillate'/'oscillation' collapse cleanly to one canonical root.
    if len(w) >= 5 and w.endswith("e"):
        w = w[:-1]
    # Normalize trailing 'y' -> 'i' on len >= 5
    if len(w) >= 5 and w.endswith("y"):
        w = w[:-1] + "i"
    return w


def extract_content_words(text: str, *, include_short_content: bool = True) -> list[str]:
    """Return deduplicated lowercase content words from ``text`` (excluding function words)."""
    out: list[str] = []
    seen: set[str] = set()
    min_len = 3 if include_short_content else 4
    for tok in normalize_raw_token(text):
        if len(tok) < min_len or tok in FUNCTION_WORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def extract_content_lemmas(text: str) -> list[str]:
    """Return deduplicated stemmed content lemmas from ``text``."""
    out: list[str] = []
    seen: set[str] = set()
    for word in extract_content_words(text):
        st = stem_word(word)
        if st and st not in seen:
            seen.add(st)
            out.append(st)
    return out


@dataclass(frozen=True)
class LexiconEntry:
    """Single typed atomic primitive in the Track-2 lexicon."""

    symbol_id: str
    slot: LexiconSlot
    surface: str
    lemma: str
    # Optional grammatical metadata used by DeterministicRealizer
    third_sg: str = ""
    plural_verb: str = ""
    gerund: str = ""
    transitive: bool = True
    rel_subtype: str = ""  # For RELATIONS: "link_pp" | "link_vp" | "clause_join"
    content_words: tuple[str, ...] = field(default_factory=tuple)
    content_stems: tuple[str, ...] = field(default_factory=tuple)

    def all_forms(self) -> tuple[str, ...]:
        """Return all lowercase surface tokens associated with this primitive."""
        raw_parts = [self.surface, self.lemma]
        if self.third_sg:
            raw_parts.append(self.third_sg)
        if self.plural_verb:
            raw_parts.append(self.plural_verb)
        if self.gerund:
            raw_parts.append(self.gerund)
        forms: list[str] = []
        seen: set[str] = set()
        for part in raw_parts:
            for w in extract_content_words(part):
                if w not in seen:
                    seen.add(w)
                    forms.append(w)
        return tuple(forms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol_id": self.symbol_id,
            "slot": self.slot.value,
            "surface": self.surface,
            "lemma": self.lemma,
            "third_sg": self.third_sg,
            "plural_verb": self.plural_verb,
            "gerund": self.gerund,
            "transitive": self.transitive,
            "rel_subtype": self.rel_subtype,
        }


# ---------------------------------------------------------------------------
# Curated Domain-Neutral Atomic Primitive Tables (~370 Mutually Disjoint Entries)
# ---------------------------------------------------------------------------

# 115 grounded concrete nouns / actors / objects / physical & structural phenomena
_RAW_ENTITIES: tuple[str, ...] = (
    "anchor", "aperture", "arc", "artery", "axle",
    "baffle", "ballast", "band", "barrier", "beacon",
    "beam", "bellows", "blade", "boundary", "bracket",
    "branch", "bridge", "buffer", "buoy", "cable",
    "cage", "caliper", "cam", "canister", "capsule",
    "carrier", "catalyst", "cavity", "cell", "chain",
    "channel", "chassis", "chisel", "chord", "circuit",
    "clamp", "clasp", "clockwork", "cluster", "coil",
    "collar", "column", "compass", "conduit", "cone",
    "core", "counterweight", "cradle", "crest", "crust",
    "crystal", "current", "cushion", "cylinder", "damper",
    "diaphragm", "disk", "dome", "draft", "drum",
    "duct", "echo", "eddy", "ember", "filament",
    "filter", "flange", "float", "flux", "foil",
    "frame", "fulcrum", "funnel", "furrow", "gasket",
    "gate", "gauge", "gear", "glyph", "gradient",
    "grain", "grating", "groove", "gyroscope", "harness",
    "helix", "hinge", "husk", "impulse", "knot",
    "lamina", "latch", "lattice", "lens", "lever",
    "loom", "loop", "magnet", "manifold", "matrix",
    "membrane", "mesh", "mirror", "mortar", "needle",
    "node", "nozzle", "orbit", "paddle", "pendulum",
    "piston", "pivot", "plume", "prism", "pulley",
)

# 85 grounded physical, structural, sensory, and abstract adjectives
_RAW_PROPERTIES: tuple[str, ...] = (
    "abrupt", "acoustic", "agile", "ambient", "angular",
    "arched", "asymmetric", "balanced", "beveled", "braided",
    "brittle", "compact", "concentric", "conductive", "convex",
    "corrugated", "curved", "cyclic", "delicate", "dense",
    "dormant", "ductile", "elastic", "etched", "faceted",
    "faint", "fibrous", "fine", "flexible", "fluid",
    "fluted", "folded", "fragile", "glazed", "granular",
    "harmonic", "helical", "hollow", "inert", "inner",
    "intact", "interlaced", "jagged", "laminar", "latent",
    "layered", "lean", "luminous", "malleable", "mineral",
    "mobile", "modular", "muted", "narrow", "nested",
    "oblique", "opaque", "outer", "parallel", "periodic",
    "permeable", "pliant", "porous", "radial", "resilient",
    "resonant", "ribbed", "rigid", "segmented", "serrated",
    "shallow", "sheer", "silent", "slender", "smooth",
    "sparse", "spiral", "steady", "steep", "subtle",
    "tapered", "taut", "translucent", "vivid", "woven",
)

# 70 grounded relational verbs: (base, third_sg, gerund, transitive)
_RAW_PROCESSES: tuple[tuple[str, str, str, bool], ...] = (
    # 52 transitive verbs
    ("absorb", "absorbs", "absorbing", True),
    ("accelerate", "accelerates", "accelerating", True),
    ("align", "aligns", "aligning", True),
    ("amplify", "amplifies", "amplifying", True),
    ("attenuate", "attenuates", "attenuating", True),
    ("bind", "binds", "binding", True),
    ("bisect", "bisects", "bisecting", True),
    ("brace", "braces", "bracing", True),
    ("calibrate", "calibrates", "calibrating", True),
    ("carve", "carves", "carving", True),
    ("circulate", "circulates", "circulating", True),
    ("compress", "compresses", "compressing", True),
    ("concentrate", "concentrates", "concentrating", True),
    ("confine", "confines", "confining", True),
    ("constrain", "constrains", "constraining", True),
    ("convert", "converts", "converting", True),
    ("counteract", "counteracts", "counteracting", True),
    ("couple", "couples", "coupling", True),
    ("deflect", "deflects", "deflecting", True),
    ("diffuse", "diffuses", "diffusing", True),
    ("disperse", "disperses", "dispersing", True),
    ("distill", "distills", "distilling", True),
    ("divert", "diverts", "diverting", True),
    ("elevate", "elevates", "elevating", True),
    ("enclose", "encloses", "enclosing", True),
    ("erode", "erodes", "eroding", True),
    ("expand", "expands", "expanding", True),
    ("fracture", "fractures", "fracturing", True),
    ("guide", "guides", "guiding", True),
    ("ignite", "ignites", "igniting", True),
    ("impede", "impedes", "impeding", True),
    ("invert", "inverts", "inverting", True),
    ("isolate", "isolates", "isolating", True),
    ("modulate", "modulates", "modulating", True),
    ("partition", "partitions", "partitioning", True),
    ("polish", "polishes", "polishing", True),
    ("propel", "propels", "propelling", True),
    ("rebalance", "rebalances", "rebalancing", True),
    ("redirect", "redirects", "redirecting", True),
    ("refine", "refines", "refining", True),
    ("regulate", "regulates", "regulating", True),
    ("reinforce", "reinforces", "reinforcing", True),
    ("renew", "renews", "renewing", True),
    ("reshape", "reshapes", "reshaping", True),
    ("sculpt", "sculpts", "sculpting", True),
    ("shield", "shields", "shielding", True),
    ("sift", "sifts", "sifting", True),
    ("stabilize", "stabilizes", "stabilizing", True),
    ("sustain", "sustains", "sustaining", True),
    ("synchronize", "synchronizes", "synchronizing", True),
    ("temper", "tempers", "tempering", True),
    ("transmit", "transmits", "transmitting", True),
    # 18 intransitive verbs
    ("coalesce", "coalesces", "coalescing", False),
    ("contract", "contracts", "contracting", False),
    ("converge", "converges", "converging", False),
    ("crystallize", "crystallizes", "crystallizing", False),
    ("decay", "decays", "decaying", False),
    ("diverge", "diverges", "diverging", False),
    ("drift", "drifts", "drifting", False),
    ("emerge", "emerges", "emerging", False),
    ("fluctuate", "fluctuates", "fluctuating", False),
    ("oscillate", "oscillates", "oscillating", False),
    ("persist", "persists", "persisting", False),
    ("propagate", "propagates", "propagating", False),
    ("rebound", "rebounds", "rebounding", False),
    ("recede", "recedes", "receding", False),
    ("resonate", "resonates", "resonating", False),
    ("ripple", "ripples", "rippling", False),
    ("settle", "settles", "settling", False),
    ("unfold", "unfolds", "unfolding", False),
)

# 48 grammatical relational connectives: (key, surface, subtype, third_sg, plural, gerund)
# Subtypes:
#   - "link_pp": prepositional / participial NP-to-NP connector (valid both as "X <rel> Y" and "X is/are <rel> Y")
#   - "link_vp": verbal NP-to-NP relational predicate ("X <third_sg/plural> Y")
#   - "clause_join": inter-clause connective ("<clause1>, <rel> <clause2>")
_RAW_RELATIONS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # 20 link_pp (spatial, causal, comparative, contrastive)
    ("beneath", "beneath", "link_pp", "", "", ""),
    ("above", "above", "link_pp", "", "", ""),
    ("alongside", "alongside", "link_pp", "", "", ""),
    ("inside", "inside", "link_pp", "", "", ""),
    ("around", "around", "link_pp", "", "", ""),
    ("beyond", "beyond", "link_pp", "", "", ""),
    ("opposite", "opposite", "link_pp", "", "", ""),
    ("triggered_by", "triggered by", "link_pp", "", "", ""),
    ("in_tension_with", "in tension with", "link_pp", "", "", ""),
    ("analogous_to", "analogous to", "link_pp", "", "", ""),
    ("counterbalanced_by", "counterbalanced by", "link_pp", "", "", ""),
    ("bounded_by", "bounded by", "link_pp", "", "", ""),
    ("offset_by", "offset by", "link_pp", "", "", ""),
    ("mediated_by", "mediated by", "link_pp", "", "", ""),
    ("anchored_to", "anchored to", "link_pp", "", "", ""),
    ("nested_within", "nested within", "link_pp", "", "", ""),
    ("separated_from", "separated from", "link_pp", "", "", ""),
    ("linked_with", "linked with", "link_pp", "", "", ""),
    ("shaped_by", "shaped by", "link_pp", "", "", ""),
    ("driven_by", "driven by", "link_pp", "", "", ""),
    # 14 link_vp (causal, transformational, comparative, contrastive verbs)
    ("transforms_into", "transforms into", "link_vp", "transforms into", "transform into", "transforming into"),
    ("emerges_from", "emerges from", "link_vp", "emerges from", "emerge from", "emerging from"),
    ("converges_toward", "converges toward", "link_vp", "converges toward", "converge toward", "converging toward"),
    ("diverges_from", "diverges from", "link_vp", "diverges from", "diverge from", "diverging from"),
    ("interlocks_with", "interlocks with", "link_vp", "interlocks with", "interlock with", "interlocking with"),
    ("competes_with", "competes with", "link_vp", "competes with", "compete with", "competing with"),
    ("depends_on", "depends on", "link_vp", "depends on", "depend on", "depending on"),
    ("resembles", "resembles", "link_vp", "resembles", "resemble", "resembling"),
    ("contrasts_with", "contrasts with", "link_vp", "contrasts with", "contrast with", "contrasting with"),
    ("yields_to", "yields to", "link_vp", "yields to", "yield to", "yielding to"),
    ("adapts_to", "adapts to", "link_vp", "adapts to", "adapt to", "adapting to"),
    ("responds_to", "responds to", "link_vp", "responds to", "respond to", "responding to"),
    ("builds_upon", "builds upon", "link_vp", "builds upon", "build upon", "building upon"),
    ("flows_through", "flows through", "link_vp", "flows through", "flow through", "flowing through"),
    # 14 clause_join (temporal, causal, contrastive, conditional inter-clause connectives)
    ("while", "while", "clause_join", "", "", ""),
    ("whereas", "whereas", "clause_join", "", "", ""),
    ("even_as", "even as", "clause_join", "", "", ""),
    ("so_that", "so that", "clause_join", "", "", ""),
    ("whenever", "whenever", "clause_join", "", "", ""),
    ("until", "until", "clause_join", "", "", ""),
    ("although", "although", "clause_join", "", "", ""),
    ("because", "because", "clause_join", "", "", ""),
    ("before", "before", "clause_join", "", "", ""),
    ("unless", "unless", "clause_join", "", "", ""),
    ("yet", "yet", "clause_join", "", "", ""),
    ("while_sustaining", "while sustaining", "clause_join", "", "", ""),
    ("without_disrupting", "without disrupting", "clause_join", "", "", ""),
    ("rather_than", "rather than", "clause_join", "", "", ""),
)

# 52 neutral framing settings / contexts (clean single nouns disjoint from ENTITIES)
_RAW_CONTEXTS: tuple[str, ...] = (
    "alcove", "aqueduct", "archipelago", "arena", "atelier",
    "atrium", "basin", "canyon", "cavern", "chamber",
    "citadel", "clearing", "colony", "corridor", "courtyard",
    "crater", "delta", "enclave", "estuary", "fjord",
    "forge", "foundry", "gallery", "glacier", "gorge",
    "grove", "harbor", "hearth", "horizon", "inlet",
    "island", "kiln", "labyrinth", "lagoon", "marsh",
    "meadow", "oasis", "observatory", "orchard", "pavilion",
    "peninsula", "plateau", "quarry", "reef", "reservoir",
    "ridge", "sanctuary", "scaffold", "terrace", "trench",
    "valley", "vault",
)


def _build_default_entries() -> list[LexiconEntry]:
    """Assemble the default ~370 domain-neutral atomic primitives."""
    entries: list[LexiconEntry] = []

    for word in _RAW_ENTITIES:
        c_words = tuple(extract_content_words(word))
        c_stems = tuple(extract_content_lemmas(word))
        entries.append(
            LexiconEntry(
                symbol_id=f"ent:{word}",
                slot=LexiconSlot.ENTITIES,
                surface=word,
                lemma=word,
                content_words=c_words,
                content_stems=c_stems,
            )
        )

    for word in _RAW_PROPERTIES:
        c_words = tuple(extract_content_words(word))
        c_stems = tuple(extract_content_lemmas(word))
        entries.append(
            LexiconEntry(
                symbol_id=f"prop:{word}",
                slot=LexiconSlot.PROPERTIES,
                surface=word,
                lemma=word,
                content_words=c_words,
                content_stems=c_stems,
            )
        )

    for base, third_sg, gerund, transitive in _RAW_PROCESSES:
        c_words = tuple(extract_content_words(f"{base} {third_sg} {gerund}"))
        c_stems = tuple(extract_content_lemmas(f"{base} {third_sg} {gerund}"))
        entries.append(
            LexiconEntry(
                symbol_id=f"proc:{base}",
                slot=LexiconSlot.PROCESSES,
                surface=base,
                lemma=base,
                third_sg=third_sg,
                plural_verb=base,
                gerund=gerund,
                transitive=transitive,
                content_words=c_words,
                content_stems=c_stems,
            )
        )

    for key, surface, subtype, third_sg, plural_verb, gerund in _RAW_RELATIONS:
        all_txt = " ".join(x for x in (surface, third_sg, plural_verb, gerund) if x)
        c_words = tuple(extract_content_words(all_txt))
        c_stems = tuple(extract_content_lemmas(all_txt))
        entries.append(
            LexiconEntry(
                symbol_id=f"rel:{key}",
                slot=LexiconSlot.RELATIONS,
                surface=surface,
                lemma=key,
                third_sg=third_sg,
                plural_verb=plural_verb,
                gerund=gerund,
                rel_subtype=subtype,
                content_words=c_words,
                content_stems=c_stems,
            )
        )

    for word in _RAW_CONTEXTS:
        c_words = tuple(extract_content_words(word))
        c_stems = tuple(extract_content_lemmas(word))
        entries.append(
            LexiconEntry(
                symbol_id=f"ctx:{word}",
                slot=LexiconSlot.CONTEXTS,
                surface=word,
                lemma=word,
                content_words=c_words,
                content_stems=c_stems,
            )
        )

    return entries


class AtomicLexicon:
    """Typed, deterministic domain-neutral atomic primitive lexicon."""

    def __init__(self, entries: Sequence[LexiconEntry]) -> None:
        by_slot_lists: dict[LexiconSlot, list[LexiconEntry]] = {
            slot: [] for slot in LexiconSlot
        }
        by_id: dict[str, LexiconEntry] = {}
        for entry in entries:
            if entry.symbol_id in by_id:
                raise ValueError(f"Duplicate symbol_id in lexicon: {entry.symbol_id!r}")
            by_id[entry.symbol_id] = entry
            by_slot_lists[entry.slot].append(entry)

        # Deterministic ordering within every slot
        self.entries_by_slot: dict[LexiconSlot, tuple[LexiconEntry, ...]] = {
            slot: tuple(sorted(items, key=lambda e: e.symbol_id))
            for slot, items in by_slot_lists.items()
        }
        self.by_id: dict[str, LexiconEntry] = by_id
        self.relations_by_subtype: dict[str, tuple[LexiconEntry, ...]] = {
            sub: tuple(
                e
                for e in self.entries_by_slot[LexiconSlot.RELATIONS]
                if e.rel_subtype == sub
            )
            for sub in ("link_pp", "link_vp", "clause_join")
        }

    @classmethod
    def default(cls) -> AtomicLexicon:
        """Build the default curated ~370-primitive domain-neutral lexicon."""
        return cls(_build_default_entries())

    def __len__(self) -> int:
        return len(self.by_id)

    def __contains__(self, symbol_id: str) -> bool:
        return symbol_id in self.by_id

    def get(self, symbol_id: str) -> LexiconEntry:
        return self.by_id[symbol_id]

    def slot_entries(self, slot: LexiconSlot) -> tuple[LexiconEntry, ...]:
        return self.entries_by_slot[slot]

    def slot_counts(self) -> dict[str, int]:
        return {slot.value: len(self.entries_by_slot[slot]) for slot in LexiconSlot}

    def sample(
        self,
        slot: LexiconSlot,
        rng: random.Random,
        *,
        exclude_ids: set[str] | frozenset[str] | None = None,
        rel_subtype: str | None = None,
        transitive: bool | None = None,
    ) -> LexiconEntry:
        """Deterministically sample a primitive from ``slot`` using ``rng``."""
        if slot == LexiconSlot.RELATIONS and rel_subtype is not None:
            pool = self.relations_by_subtype.get(rel_subtype, ())
        else:
            pool = self.entries_by_slot[slot]

        if transitive is not None and slot == LexiconSlot.PROCESSES:
            sub = tuple(e for e in pool if e.transitive is transitive)
            if sub:
                pool = sub

        if exclude_ids:
            filtered = tuple(e for e in pool if e.symbol_id not in exclude_ids)
            if filtered:
                pool = filtered

        if not pool:
            raise ValueError(
                f"No available lexicon entries for slot={slot.value} "
                f"(rel_subtype={rel_subtype}, transitive={transitive})."
            )
        return pool[rng.randrange(len(pool))]

    def deterministic_substitute(
        self,
        slot: LexiconSlot,
        seed_key: str,
        used_lemmas: set[str],
        *,
        rel_subtype: str | None = None,
        transitive: bool | None = None,
    ) -> LexiconEntry | None:
        """Pick a deterministic fallback entry whose content lemmas do not collide with ``used_lemmas``."""
        if slot == LexiconSlot.RELATIONS and rel_subtype is not None:
            pool = self.relations_by_subtype.get(rel_subtype, ())
        else:
            pool = self.entries_by_slot[slot]
        if transitive is not None and slot == LexiconSlot.PROCESSES:
            sub = tuple(e for e in pool if e.transitive is transitive)
            if sub:
                pool = sub
        if not pool:
            return None

        # Stable hash offset independent of PYTHONHASHSEED
        acc = 2166136261
        for ch in seed_key:
            acc = ((acc ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        start = acc % len(pool)
        n = len(pool)
        for offset in range(n):
            cand = pool[(start + offset) % n]
            if not any(st in used_lemmas for st in cand.content_stems):
                return cand
        return None


def _match_trigger_overlap(
    entry: LexiconEntry,
    target_words: frozenset[str],
    target_stems: frozenset[str],
    target_prefixes: tuple[str, ...],
    *,
    min_prefix_len: int = 4,
) -> tuple[str, str] | None:
    """Return ``(matched_token, reason)`` if ``entry`` overlaps any target trigger token.

    Checks three strict criteria across every morphological form of ``entry``:
      1. ``exact``: exact normalized lowercase content-word match.
      2. ``stem``: exact stem match via ``stem_word``.
      3. ``prefix``: guarded prefix match where ``min(len(a), len(b)) >= min_prefix_len``
         and one word/stem is a prefix of the other (catching morphological families like
         ``magnet``/``magnetic``/``magnetism`` or ``water``/``watershed`` without
         short-prefix false positives like ``art``/``artery``).
    """
    entry_words = entry.all_forms()
    entry_stems = entry.content_stems or tuple(
        dict.fromkeys(stem_word(w) for w in entry_words if stem_word(w))
    )

    for w in entry_words:
        if w in target_words:
            return (w, "exact")

    for st in entry_stems:
        if st in target_stems:
            return (st, "stem")

    # Guarded prefix overlap against both normalized target words and stems
    for ew in entry_words:
        if len(ew) < min_prefix_len:
            continue
        for tp in target_prefixes:
            if ew.startswith(tp) or tp.startswith(ew):
                return (tp, "prefix")

    for st in entry_stems:
        if len(st) < min_prefix_len:
            continue
        for tp in target_prefixes:
            if st.startswith(tp) or tp.startswith(st):
                return (tp, "prefix")

    return None


class ScreenedLexicon(AtomicLexicon):
    """AtomicLexicon screened disjoint against target SAE feature trigger tokens."""

    def __init__(
        self,
        entries: Sequence[LexiconEntry],
        *,
        removed_by_slot: dict[LexiconSlot, list[str]],
        removed_reasons: dict[str, tuple[str, str]],
        target_trigger_tokens: frozenset[str],
        total_original: int,
    ) -> None:
        super().__init__(entries)
        self.removed_by_slot: dict[LexiconSlot, list[str]] = {
            slot: list(removed_by_slot.get(slot, ())) for slot in LexiconSlot
        }
        self.removed_reasons: dict[str, tuple[str, str]] = dict(removed_reasons)
        self.target_trigger_tokens: frozenset[str] = target_trigger_tokens
        self.total_original: int = int(total_original)
        self.total_retained: int = len(self.by_id)
        self.total_removed: int = len(self.removed_reasons)

    def screening_summary(self) -> dict[str, Any]:
        """Return JSON-safe audit summary of exact & stem/prefix removals."""
        reason_counts = {"exact": 0, "stem": 0, "prefix": 0}
        for _, reason in self.removed_reasons.values():
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        return {
            "total_original": self.total_original,
            "total_retained": self.total_retained,
            "total_removed": self.total_removed,
            "num_target_triggers": len(self.target_trigger_tokens),
            "retained_by_slot": self.slot_counts(),
            "removed_by_slot": {
                slot.value: len(ids) for slot, ids in self.removed_by_slot.items()
            },
            "removed_reason_counts": reason_counts,
            "removed_symbol_ids": sorted(self.removed_reasons.keys()),
        }

    def verify_disjoint(
        self,
        target_trigger_tokens: Iterable[str] | None = None,
        *,
        min_prefix_len: int = 4,
    ) -> bool:
        """Return True iff ZERO surviving entries overlap ``target_trigger_tokens``."""
        raw_triggers = (
            self.target_trigger_tokens
            if target_trigger_tokens is None
            else target_trigger_tokens
        )
        t_words, t_stems, t_prefixes = _prepare_trigger_sets(
            raw_triggers, min_prefix_len=min_prefix_len
        )
        for entry in self.by_id.values():
            if (
                _match_trigger_overlap(
                    entry,
                    t_words,
                    t_stems,
                    t_prefixes,
                    min_prefix_len=min_prefix_len,
                )
                is not None
            ):
                return False
        return True


def _prepare_trigger_sets(
    target_trigger_tokens: Iterable[str],
    *,
    min_prefix_len: int = 4,
) -> tuple[frozenset[str], frozenset[str], tuple[str, ...]]:
    """Build normalized exact word, stem, and prefix trigger sets."""
    words: set[str] = set()
    stems: set[str] = set()
    prefixes: set[str] = set()

    for raw in target_trigger_tokens:
        for tok in normalize_raw_token(str(raw)):
            if len(tok) < 3 or tok in FUNCTION_WORDS:
                continue
            words.add(tok)
            st = stem_word(tok)
            if st and len(st) >= 3 and st not in FUNCTION_WORDS:
                stems.add(st)
                if len(st) >= min_prefix_len:
                    prefixes.add(st)
            if len(tok) >= min_prefix_len:
                prefixes.add(tok)

    return frozenset(words), frozenset(stems), tuple(sorted(prefixes))


def collect_trigger_tokens_from_bank(pos_top_tokens: Sequence[Sequence[str]]) -> set[str]:
    """Flatten ``CuratedConceptBank.pos_top_tokens`` into a clean trigger token set."""
    out: set[str] = set()
    for tok_list in pos_top_tokens:
        for tok in tok_list:
            for w in normalize_raw_token(tok):
                if len(w) >= 3 and w not in FUNCTION_WORDS:
                    out.add(w)
    return out


def screen_lexicon_against_targets(
    lexicon: AtomicLexicon,
    target_trigger_tokens: Iterable[str],
    *,
    min_prefix_len: int = 4,
    min_per_slot: int = 1,
) -> ScreenedLexicon:
    """Filter ``lexicon`` so ZERO surviving primitives overlap target trigger lemmas.

    Performs deterministic exact + stem + guarded-prefix screening, logs exact
    removed counts and reasons per slot, and preserves deterministic seeded lookup.
    """
    raw_triggers = frozenset(str(t) for t in target_trigger_tokens)
    t_words, t_stems, t_prefixes = _prepare_trigger_sets(
        raw_triggers, min_prefix_len=min_prefix_len
    )

    retained: list[LexiconEntry] = []
    removed_by_slot: dict[LexiconSlot, list[str]] = {slot: [] for slot in LexiconSlot}
    removed_reasons: dict[str, tuple[str, str]] = {}

    for slot in LexiconSlot:
        for entry in lexicon.entries_by_slot[slot]:
            match = _match_trigger_overlap(
                entry,
                t_words,
                t_stems,
                t_prefixes,
                min_prefix_len=min_prefix_len,
            )
            if match is not None:
                removed_by_slot[slot].append(entry.symbol_id)
                removed_reasons[entry.symbol_id] = match
            else:
                retained.append(entry)

    screened = ScreenedLexicon(
        retained,
        removed_by_slot=removed_by_slot,
        removed_reasons=removed_reasons,
        target_trigger_tokens=raw_triggers,
        total_original=len(lexicon),
    )

    for slot in LexiconSlot:
        if len(screened.entries_by_slot[slot]) < min_per_slot:
            raise ValueError(
                f"Lexicon screening depleted slot {slot.value}: "
                f"{len(screened.entries_by_slot[slot])} < {min_per_slot} remaining."
            )

    return screened


__all__ = [
    "AtomicLexicon",
    "FUNCTION_WORDS",
    "LexiconEntry",
    "LexiconSlot",
    "ScreenedLexicon",
    "collect_trigger_tokens_from_bank",
    "extract_content_lemmas",
    "extract_content_words",
    "normalize_raw_token",
    "screen_lexicon_against_targets",
    "stem_word",
]

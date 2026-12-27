"""Coherent Base-LLM Semantic Mutator (``google/gemma-3-270m``) & Proposition Genome.

Cures Phase 3's 100% Mad-Libs "Deepity" surrealism by replacing deterministic
slot-template splicing with a tiny **base (non-RLHF, non-instruct)** causal LM
(``google/gemma-3-270m``, 0.49 GB BF16) acting purely as a local syntactic and
semantic variation operator over short, natural English conceptual statements
(``12-34`` words).

Four Picbreeder-analogous variation operators (all zero-target-leakage, pure
few-shot base-model completion with precomputed prefix KV caches):
  1. ``elaborate_detail(parent)`` — adds one concrete mechanistic/visual detail
     (NEAT ``add_node`` / complexification analog).
  2. ``conceptual_bridge(parent_a, parent_b)`` — synthesizes two distinct
     lineages into one coherent bridging statement (crossover analog).
  3. ``domain_pivot(parent)`` — reframes the underlying pattern in a different
     real-world domain (exaptation / novelty jump operator).
  4. ``local_refine(parent)`` — focused in-basin structural/vividness refinement
     for opportunistic bursts (NEVER sees target concept names or SAE triggers!).
"""

from __future__ import annotations

import copy
import math
import random
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_efe_picbreeder.engine.cascading_exaptation import Track2SubstrateHooks
from llm_efe_picbreeder.teacher.discrete_eot import compute_ngram_repetition

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_URL_OR_MARKUP_RE = re.compile(r"(https?://|www\.|<[^>]+>|```|\b[A-Z]{4,}\b)")
_LABEL_PREFIX_RE = re.compile(
    r"^(?:output|after|refined|blended|pivoted|input|before|draft|first|second|combined|expanded|new domain|original|statement|sentence)\s*:\s*",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:;|,\s+(?:and|while|whereas|which|while|but|so|as)\b|,\s+)\s*", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Pure Base-Model Few-Shot Prefixes (ZERO RLHF / Chat Templates / SAE Triggers)
# ---------------------------------------------------------------------------

MUTATION_OPERATOR_PREFIXES: dict[str, str] = {
    "elaborate_detail": (
        "Add one concrete factual detail to each statement in one clear, plain English line (14 to 26 words).\n"
        "Before: Rivers slowly carry sediment from high mountain areas toward the coast.\n"
        "After: Fast mountain rivers carry loose sand and silt from steep valleys toward the coast, forming broad flat deltas where water slows down.\n"
        "Before: Warm air rises above paved city streets during sunny summer afternoons.\n"
        "After: Warm air rises above paved city streets during sunny summer afternoons, drawing cooler winds inward from nearby parks and open water.\n"
    ),
    "conceptual_bridge": (
        "Combine two separate ideas into one clear, plain English line (16 to 28 words) that explains how they connect.\n"
        "First: Modern cities build wide public transit lines to reduce traffic congestion during rush hour.\n"
        "Second: Cleaner urban air helps lower long-term breathing problems among local residents.\n"
        "Blended: Expanding public transit lines reduces heavy commuter traffic in large cities, which improves local air quality and lowers breathing problems for residents.\n"
        "First: Thick tree bark protects living inner wood from freezing winter temperatures.\n"
        "Second: Insulated walls reduce heat loss inside northern homes during cold winter months.\n"
        "Blended: Just as thick outer bark protects trees from winter cold, well-insulated building walls trap indoor warmth and reduce energy use in northern climates.\n"
    ),
    "domain_pivot": (
        "Express the same general mechanism in a completely different real-world field in one clear, plain English line (14 to 26 words).\n"
        "Before: Canal locks raise and lower heavy cargo boats smoothly between different water levels along inland waterways.\n"
        "Pivoted: Customs checkpoints inspect and clear international freight shipments smoothly under shared trade rules between neighboring countries.\n"
        "Before: Mechanical governors regulate steam flow to keep factory engines running at a steady speed.\n"
        "Pivoted: Regional power grids balance electrical supply across substations to keep residential lighting and heating steady during peak evening demand.\n"
    ),
    "local_refine": (
        "Rewrite the draft statement to be clearer, more natural, and more informative in plain English (14 to 26 words) while keeping the same topic.\n"
        "Draft: Old ships moved goods across the sea between busy port towns.\n"
        "Refined: Commercial sailing vessels carried trade goods across open coastal routes between major regional port cities throughout the year.\n"
        "Draft: Morning sun heats the ground and helps new green stems grow in spring.\n"
        "Refined: Direct spring sunlight warms damp surface soil each morning, helping young green shoots grow steadily after winter frost ends.\n"
    ),
}

# Domain-neutral, plain encyclopedic initial seed statements (13-22 words each, natural Wikipedia register).
# Broad everyday physical, civic, economic, and natural observations with zero targeted concept engineering.
DEFAULT_NEUTRAL_SEEDS: tuple[str, ...] = (
    "Water from melting snow flows down mountain streams into larger rivers and valleys during the spring.",
    "Direct sunlight enters large windows during the morning and helps warm indoor rooms throughout the winter.",
    "Regular ferry services cross the bay each day to carry commuters between coastal towns and the city center.",
    "Fallen leaves collect on the forest floor in autumn and slowly break down into nutrients for the soil.",
    "Local workers use timber and steel supports to build strong bridges across small rivers in rural areas.",
    "Ocean waves move sand and small stones along the shoreline and gradually reshape the shape of beaches.",
    "Many species of birds travel north each spring along major rivers to find food and safe nesting areas.",
    "Heavy winter snow falls across high mountain ranges and provides fresh drinking water when it melts in summer.",
    "Local bakeries prepare fresh bread early every morning so residents can buy food before the workday starts.",
    "Tree roots hold loose soil together on steep slopes and help prevent landslides during periods of heavy rain.",
    "Modern street lights along public sidewalks improve visibility at night and help people travel safely after dark.",
    "Public bus lines connect neighboring towns whenever heavy seasonal rain forces the closure of smaller rural roads.",
    "Cool coastal fog moves inland during the early morning and brings light moisture to dry fields in summer.",
    "Traditional workshops heat shaped clay pots inside brick ovens to create durable containers for storing water and food.",
    "Weekly outdoor markets allow local farmers and city residents to buy and sell fresh seasonal fruit and vegetables.",
    "Strong autumn winds carry lightweight seeds away from forest trees into open fields where new saplings can grow.",
    "Low stone walls divide open hillside pastures into smaller sections that help shelter grazing animals from cold winds.",
    "Wind turbines along the coast use moving air to produce clean electrical power for nearby towns and homes.",
    "Shallow rock pools along the coast hold ocean water at low tide and shelter small fish from larger animals.",
    "Local textile factories weave natural wool fibers into warm fabrics used to make coats for cold winter weather.",
    "Natural lightning storms sometimes start small grass fires across dry plains that clear old brush for fresh growth.",
    "Public walking trails pass through northern pine forests and link remote mountain cabins to paved roads in the valley.",
    "Cool evening air moves down from nearby hills and helps reduce summer heat across crowded city neighborhoods after sunset.",
    "Watchmakers carefully assemble small metal springs and gears so mechanical clocks keep accurate time throughout the day.",
)


# ---------------------------------------------------------------------------
# Proposition Genome & Clause Decomposition
# ---------------------------------------------------------------------------


def count_proposition_words(text: str) -> int:
    """Count clean alphabetic words in a proposition."""
    return len(_WORD_RE.findall(str(text)))


def split_proposition_clauses(text: str) -> list[str]:
    """Decompose a proposition into clean constituent clauses for complexity & surgical edits."""
    cleaned = str(text).strip().rstrip(".!?")
    if not cleaned:
        return []
    parts = [p.strip(" ,;:-") for p in _CLAUSE_SPLIT_RE.split(cleaned) if p.strip(" ,;:-")]
    if len(parts) >= 2:
        return parts
    # Fallback split around midpoint coordinating boundary if single long sentence
    words = cleaned.split()
    if len(words) >= 14:
        mid = len(words) // 2
        return [" ".join(words[:mid]), " ".join(words[mid:])]
    return [cleaned]


def _build_clause_graph(clauses: Sequence[str], depth: int) -> tuple[dict[int, str], list[tuple[int, int]]]:
    """Represent proposition structure as a lightweight DAG for engine complexity tracking."""
    nodes: dict[int, str] = {0: "ROOT"}
    edges: list[tuple[int, int]] = []
    if not clauses:
        return nodes, edges
    for idx, cl in enumerate(clauses, start=1):
        nodes[idx] = cl[:48]
        edges.append((idx, 0))
    # Add elaboration-chain nodes when depth > 1 so complexification is reflected cleanly
    for d_i in range(1, max(1, int(depth))):
        nid = len(nodes)
        nodes[nid] = f"elab_{d_i}"
        edges.append((nid, max(1, nid - 1)))
    return nodes, edges


class PropositionIDTracker:
    """Monotonic genome ID allocator for Track-2A PropositionGenome lineages."""

    def __init__(self, start_id: int = 1) -> None:
        self._next_id = int(start_id)

    def next_genome_id(self) -> int:
        gid = self._next_id
        self._next_id += 1
        return gid


@dataclass
class PropositionGenome:
    """Natural-language conceptual proposition genome compatible with Track2CascadingRunner."""

    genome_id: int
    text: str
    parents: tuple[int, ...] = field(default_factory=tuple)
    generation: int = 0
    operator: str = "init"
    elaboration_depth: int = 1
    clauses: list[str] = field(default_factory=list)
    ancestry_tags: set[str] = field(default_factory=set)
    is_burst_refined: bool = False
    nodes: dict[int, str] = field(default_factory=dict)
    edges: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.text = str(self.text).strip()
        if not isinstance(self.parents, tuple):
            self.parents = tuple(int(p) for p in self.parents)
        if not isinstance(self.ancestry_tags, set):
            self.ancestry_tags = {str(t) for t in self.ancestry_tags}
        if not self.clauses:
            self.clauses = split_proposition_clauses(self.text)
        if not self.nodes:
            self.nodes, self.edges = _build_clause_graph(self.clauses, self.elaboration_depth)

    @property
    def num_words(self) -> int:
        return count_proposition_words(self.text)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def max_depth(self) -> int:
        return int(self.elaboration_depth)

    def clone(
        self,
        *,
        new_genome_id: int | None = None,
        parents: tuple[int, ...] | None = None,
        generation: int | None = None,
        is_burst_refined: bool | None = None,
    ) -> "PropositionGenome":
        return PropositionGenome(
            genome_id=self.genome_id if new_genome_id is None else int(new_genome_id),
            text=str(self.text),
            parents=self.parents if parents is None else tuple(int(p) for p in parents),
            generation=self.generation if generation is None else int(generation),
            operator=str(self.operator),
            elaboration_depth=int(self.elaboration_depth),
            clauses=list(self.clauses),
            ancestry_tags=set(self.ancestry_tags),
            is_burst_refined=self.is_burst_refined if is_burst_refined is None else bool(is_burst_refined),
            nodes=dict(self.nodes),
            edges=list(self.edges),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": int(self.genome_id),
            "text": str(self.text),
            "parents": list(self.parents),
            "generation": int(self.generation),
            "operator": str(self.operator),
            "elaboration_depth": int(self.elaboration_depth),
            "clauses": list(self.clauses),
            "ancestry_tags": sorted(self.ancestry_tags),
            "is_burst_refined": bool(self.is_burst_refined),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PropositionGenome":
        return cls(
            genome_id=int(data["genome_id"]),
            text=str(data["text"]),
            parents=tuple(int(p) for p in data.get("parents", ())),
            generation=int(data.get("generation", 0)),
            operator=str(data.get("operator", "init")),
            elaboration_depth=int(data.get("elaboration_depth", 1)),
            clauses=list(data.get("clauses", ())),
            ancestry_tags=set(data.get("ancestry_tags", ())),
            is_burst_refined=bool(data.get("is_burst_refined", False)),
        )


# ---------------------------------------------------------------------------
# Text Cleaning, Bounded Length & Zero-Leakage Guards
# ---------------------------------------------------------------------------


_MIN_WORDS_DEFAULT = 12
_MIN_WORDS_DEPRECATION_WARNED = False


def clean_generated_proposition(
    raw_text: str,
    *,
    min_words: int = 12,
    max_words: int = 34,
    soft_min_words: int = 9,
) -> str | None:
    """Clean raw base-LLM completion into a single fluent bounded proposition.

    Returns ``None`` if the completion is malformed, repetitive, contains markup/URLs,
    or falls outside ``[soft_min_words, max_words]``.

    ``min_words`` is deprecated and ignored: the effective lower bound is
    ``soft_min_words``. Enforcing ``min_words`` (default 12) would reject the 9 to 11
    word propositions that the generation stop rule (which uses ``soft_min_words``)
    produces. A non-default value triggers a one-time ``DeprecationWarning``.
    """
    global _MIN_WORDS_DEPRECATION_WARNED
    if int(min_words) != _MIN_WORDS_DEFAULT and not _MIN_WORDS_DEPRECATION_WARNED:
        _MIN_WORDS_DEPRECATION_WARNED = True
        warnings.warn(
            f"clean_generated_proposition(min_words={min_words}) is ignored; the lower word "
            f"bound is soft_min_words={soft_min_words}.",
            DeprecationWarning,
            stacklevel=2,
        )
    if not raw_text or not str(raw_text).strip():
        return None

    # Take first non-empty line and strip any prompt-echo labels/quotes
    lines = [ln.strip() for ln in str(raw_text).splitlines() if ln.strip()]
    if not lines:
        return None
    line = lines[0]
    line = _LABEL_PREFIX_RE.sub("", line).strip()
    line = line.strip("\"'`*-• \t")
    # Normalize curly quotes & whitespace cleanly
    line = line.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    line = re.sub(r"\s+", " ", line).strip()

    if not line or _URL_OR_MARKUP_RE.search(line):
        return None
    # Reject non-ASCII garbage or heavy digit/symbol clutter
    ascii_letters = sum(1 for c in line if c.isascii() and c.isalpha())
    if ascii_letters / max(1, len(line)) < 0.68:
        return None

    # Extract clean first complete sentence (strictly require natural sentence termination,
    # skipping abbreviation/initial/decimal periods such as "U.S." or "Dr. Hale").
    raw_matches = list(re.finditer(r"[.!?](?:\s|$)", line))
    sent_matches = [
        m for m in raw_matches
        if _ends_with_complete_sentence(line[: m.start() + 1], min_words=1)
    ]
    if not sent_matches:
        return None
    first_end = sent_matches[0].start() + 1
    s1 = line[:first_end].strip()
    w1 = count_proposition_words(s1)
    if soft_min_words <= w1 <= max_words:
        chosen = s1
    elif len(sent_matches) >= 2:
        second_end = sent_matches[1].start() + 1
        s12 = line[:second_end].strip()
        if soft_min_words <= count_proposition_words(s12) <= max_words:
            chosen = s12
        else:
            return None
    else:
        return None

    # Capitalize start & ensure clean terminal period
    if chosen and chosen[0].islower():
        chosen = chosen[0].upper() + chosen[1:]

    n_words = count_proposition_words(chosen)
    if n_words < soft_min_words or n_words > max_words:
        return None

    # Reject self-repetition loops & repeated phrase echoes (e.g. "major urban routes ... major urban routes")
    if compute_ngram_repetition(chosen, ns=(2, 3)) > 0.12:
        return None

    # Reject trivial filler-prefix meta commentary
    low = chosen.lower()
    if any(
        bad in low
        for bad in (
            "this sentence",
            "the sentence",
            "in this example",
            "rewrite",
            "prompt",
            "before:",
            "after:",
            "draft:",
            "refined:",
            "blended:",
            "pivoted:",
        )
    ):
        return None

    return chosen


def verify_zero_prompt_trigger_leakage(
    forbidden_triggers: Sequence[str] | set[str],
    *,
    prefixes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit mutation operator prompts for any mention of target SAE trigger words.

    Specifically checks that ``local_refine`` (and all other operators) contain zero
    injected target-concept names and are completely agnostic to target SAE indices.
    """
    pfx_map = prefixes or MUTATION_OPERATOR_PREFIXES
    trig_set = {str(t).strip().lower() for t in forbidden_triggers if len(str(t).strip()) >= 5}
    overlaps: dict[str, list[str]] = {}
    for op_name, pfx_text in pfx_map.items():
        words = {w.lower() for w in _WORD_RE.findall(pfx_text)}
        hits = sorted(words & trig_set)
        overlaps[op_name] = hits
    return {
        "local_refine_is_concept_agnostic": len(overlaps.get("local_refine", ())) == 0,
        "operator_word_overlaps": overlaps,
        "total_overlap_words": sum(len(v) for v in overlaps.values()),
    }


_ABBREV_ENDINGS: frozenset[str] = frozenset(
    {
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "prof.",
        "st.",
        "jr.",
        "sr.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "u.s.",
        "u.k.",
        "no.",
        "fig.",
        "vol.",
        "al.",
        "inc.",
        "ltd.",
    }
)


def _ends_with_complete_sentence(decoded: str, min_words: int = 8) -> bool:
    """Return True iff ``decoded`` ends with sentence-final punctuation (not an abbreviation/decimal)."""
    s = decoded.strip()
    if not s or s[-1] not in ".!?":
        return False
    tokens = s.split()
    if len(tokens) < max(1, int(min_words)):
        return False
    if s[-1] in "!?":
        return True
    last_tok = tokens[-1].strip("\"'()[]")
    low = last_tok.lower()
    if low in _ABBREV_ENDINGS:
        return False
    # Reject single-letter initials (e.g. "U.", "A.", "U.S.") and decimal prefixes ("3.")
    if re.search(r"(?:^|\.)[A-Za-z]\.$", last_tok) or re.search(r"\d\.$", last_tok):
        return False
    return True


def _normalize_for_dedup(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


# ---------------------------------------------------------------------------
# Base-LLM Semantic Mutator (google/gemma-3-270m, KV-Cached Few-Shot Prefixes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMMutatorConfig:
    """Configuration for the ``google/gemma-3-270m`` base-LLM semantic mutator."""

    model_id: str = "google/gemma-3-270m"
    local_files_only: bool = True
    cpu_bf16: bool = True
    num_threads: int = 6
    max_new_tokens: int = 32
    temperature: float = 0.85
    top_p: float = 0.92
    min_words: int = 12
    max_words: int = 34
    soft_min_words: int = 9
    max_retries: int = 1
    use_prefix_kv_cache: bool = True
    # Read by the mutator of phase 5B alone; BaseLLMMutator always retries a failed slot with its own request. False
    # repeats the runs stored before 2026-12-23: a spare of another request filled a failed slot, with other parents and
    # often another operator, and a retry that copied its parent was accepted.
    retry_own_request: bool = True
    # Read by UnifiedBatchLLMMutator alone. False repeats the stored phase 5B runs.
    unified_sentence_stop: bool = False


class BaseLLMMutator:
    """Pure base-LLM syntactic/semantic variation engine (no chat template, no RLHF judge).

    Uses ``google/gemma-3-270m`` with precomputed few-shot operator prefix KV caches
    to execute parallel batched semantic mutations across all 4 Picbreeder operators:
      - ``elaborate_detail(parent)``
      - ``conceptual_bridge(parent_a, parent_b)``
      - ``domain_pivot(parent)``
      - ``local_refine(parent)``
    """

    def __init__(
        self,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        config: LLMMutatorConfig | None = None,
        generate_fn: Callable[[str, Sequence[str], random.Random], list[str]] | None = None,
    ) -> None:
        self.cfg = config or LLMMutatorConfig()
        self.model = model
        self.tokenizer = tokenizer
        self._custom_generate_fn = generate_fn
        self._prefix_kv_caches: dict[str, tuple[Any, int]] = {}
        self._newline_token_id: int | None = None
        self._eos_ids: list[int] = []

        self.total_generated: int = 0
        self.total_clean_first_try: int = 0
        self.total_retries: int = 0
        self.total_fallbacks: int = 0
        # Number of batches where the prefix-KV sampler raised and model.generate was used instead
        self.kv_path_fallbacks: int = 0
        self._kv_fallback_warned: bool = False
        self.op_counts: dict[str, int] = {k: 0 for k in MUTATION_OPERATOR_PREFIXES}  # as requested
        self.emitted_op_counts: dict[str, int] = {}  # of the genomes that were returned
        self.total_spares_used: int = 0

        if self.tokenizer is not None:
            self.tokenizer.padding_side = "left"
            raw_eos = getattr(self.tokenizer, "eos_token_id", None)
            if self.tokenizer.pad_token_id is None and raw_eos is not None:
                if isinstance(raw_eos, (list, tuple)):
                    if raw_eos:
                        self.tokenizer.pad_token_id = int(raw_eos[0])
                elif getattr(self.tokenizer, "eos_token", None) is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    self.tokenizer.pad_token_id = int(raw_eos)
            nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
            self._newline_token_id = int(nl_ids[-1]) if nl_ids else None
            eos: list[int] = []
            if isinstance(raw_eos, (list, tuple, set)):
                for eid in raw_eos:
                    if eid is not None:
                        ei = int(eid)
                        if ei not in eos:
                            eos.append(ei)
            elif raw_eos is not None:
                eos.append(int(raw_eos))
            if self._newline_token_id is not None and self._newline_token_id not in eos:
                eos.append(self._newline_token_id)
            self._eos_ids = eos

        if self.model is not None and self.tokenizer is not None and self.cfg.use_prefix_kv_cache:
            self._precompute_prefix_caches()

    @classmethod
    def from_pretrained(
        cls,
        config: LLMMutatorConfig | None = None,
    ) -> "BaseLLMMutator":
        """Load tiny ``google/gemma-3-270m`` base model on pinned CPU BF16 threads."""
        cfg = config or LLMMutatorConfig()
        torch.set_num_threads(int(cfg.num_threads))
        dtype = torch.bfloat16 if cfg.cpu_bf16 else torch.float32
        tok = AutoTokenizer.from_pretrained(cfg.model_id, local_files_only=cfg.local_files_only)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=cfg.local_files_only,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return cls(model=model, tokenizer=tok, config=cfg)

    @torch.inference_mode()
    def _precompute_prefix_caches(self) -> None:
        """Precompute immutable KV caches for all 4 few-shot operator prefixes."""
        assert self.model is not None and self.tokenizer is not None
        model_dev = next(self.model.parameters()).device
        for op_name, prefix_text in MUTATION_OPERATOR_PREFIXES.items():
            p_ids = self.tokenizer.encode(prefix_text, add_special_tokens=True)
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=model_dev)
            out = self.model(input_ids=p_tensor, use_cache=True)
            self._prefix_kv_caches[op_name] = (out.past_key_values, int(p_tensor.shape[1]))

    @property
    def cached_prefix_lengths(self) -> dict[str, int]:
        return {k: int(v[1]) for k, v in self._prefix_kv_caches.items()}

    def _format_suffix(self, op_name: str, text_a: str, text_b: str | None = None) -> str:
        if op_name == "elaborate_detail":
            return f"Before: {text_a}\nAfter:"
        if op_name == "conceptual_bridge":
            b_txt = text_b if text_b is not None else text_a
            return f"First: {text_a}\nSecond: {b_txt}\nBlended:"
        if op_name == "domain_pivot":
            return f"Before: {text_a}\nPivoted:"
        if op_name == "local_refine":
            return f"Draft: {text_a}\nRefined:"
        raise ValueError(f"Unknown mutation operator: {op_name!r}")

    @torch.inference_mode()
    def _generate_batch_for_op(
        self,
        op_name: str,
        suffixes: Sequence[str],
        rng: random.Random,
        *,
        temperature_boost: float = 0.0,
    ) -> list[str]:
        if not suffixes:
            return []
        if self._custom_generate_fn is not None:
            return list(self._custom_generate_fn(op_name, suffixes, rng))
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("BaseLLMMutator requires either a loaded model/tokenizer or generate_fn.")

        bs = len(suffixes)
        temp = max(0.2, float(self.cfg.temperature) + float(temperature_boost))
        top_p = float(self.cfg.top_p)
        seed_val = rng.randrange(1, 2**31 - 1)

        # Fast KV-cached prefix generation when prefix cache exists;
        # falls back cleanly to standard model.generate if cache API differs.
        if self.cfg.use_prefix_kv_cache and op_name in self._prefix_kv_caches:
            try:
                return self._generate_with_prefix_kv(
                    op_name=op_name,
                    suffixes=suffixes,
                    temperature=temp,
                    top_p=top_p,
                    seed=seed_val,
                )
            except (AttributeError, TypeError, RuntimeError) as exc:
                # The fallback below is a different sampler (model.generate over the full
                # prompt); count it and warn once so it is not silent.
                self.kv_path_fallbacks += 1
                if not self._kv_fallback_warned:
                    self._kv_fallback_warned = True
                    warnings.warn(
                        f"BaseLLMMutator: prefix-KV generation failed for op {op_name!r} with "
                        f"{exc!r}; falling back to model.generate (counted in kv_path_fallbacks).",
                        RuntimeWarning,
                        stacklevel=2,
                    )

        prefix = MUTATION_OPERATOR_PREFIXES[op_name]
        prompts = [prefix + s for s in suffixes]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True)
        model_dev = next(self.model.parameters()).device
        enc = {k: v.to(model_dev) for k, v in enc.items()}
        prompt_len = int(enc["input_ids"].shape[1])
        fork_devs = [model_dev.index if model_dev.index is not None else 0] if model_dev.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(seed_val)
            out = self.model.generate(
                **enc,
                max_new_tokens=int(self.cfg.max_new_tokens),
                do_sample=True,
                temperature=temp,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self._eos_ids if self._eos_ids else self.tokenizer.eos_token_id,
                use_cache=True,
            )
        return [
            self.tokenizer.decode(out[i, prompt_len:], skip_special_tokens=True)
            for i in range(bs)
        ]

    @torch.inference_mode()
    def _generate_with_prefix_kv(
        self,
        *,
        op_name: str,
        suffixes: Sequence[str],
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[str]:
        """Batched top-p nucleus sampling reusing precomputed few-shot prefix KV cache.

        Eliminates redundant prefix forward compute on every mutation batch while
        preserving exact left-padded RoPE position_ids and abbreviation-safe early stopping.
        """
        assert self.model is not None and self.tokenizer is not None
        base_kv, p_len = self._prefix_kv_caches[op_name]
        bs = len(suffixes)
        model_dev = next(self.model.parameters()).device

        # Tokenize suffix batch (left-padded so last token is always the prompt colon!)
        suf_enc = self.tokenizer(
            list(suffixes),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        suf_ids = suf_enc["input_ids"].to(model_dev)
        suf_attn = suf_enc["attention_mask"].to(model_dev)
        suf_len = int(suf_ids.shape[1])
        full_attn = torch.cat(
            [torch.ones((bs, p_len), dtype=suf_attn.dtype, device=model_dev), suf_attn],
            dim=1,
        )
        # Explicit left-padding-aware position_ids aligned immediately past prefix length p_len!
        full_pos = (full_attn.long().cumsum(dim=-1) - 1).clamp_min(0)
        suf_pos = full_pos[:, p_len:]
        prefill_cache_pos = torch.arange(p_len, p_len + suf_len, dtype=torch.long, device=model_dev)

        kv = copy.deepcopy(base_kv)
        if bs > 1:
            kv.batch_repeat_interleave(bs)

        # Normalize scalar or list-valued eos_token_id cleanly
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, (list, tuple)):
            eos_ids_set = {int(x) for x in raw_eos if x is not None}
            eos_id = int(raw_eos[0]) if raw_eos else 1
        elif raw_eos is not None:
            eos_id = int(raw_eos)
            eos_ids_set = {eos_id}
        else:
            eos_id = 1
            eos_ids_set = {1}
        if self._eos_ids:
            eos_ids_set.update(int(x) for x in self._eos_ids)
        eos_ids_t = torch.tensor(sorted(eos_ids_set), dtype=torch.long, device=model_dev)

        nl_id = self._newline_token_id
        # Collect period/exclamation/question token IDs for abbreviation-safe early-stopping
        stop_punct_ids: set[int] = set()
        for p_ch in (".", "!", "?"):
            pids = self.tokenizer.encode(p_ch, add_special_tokens=False)
            if pids:
                stop_punct_ids.add(int(pids[-1]))
        stop_punct_t = (
            torch.tensor(sorted(stop_punct_ids), dtype=torch.long, device=model_dev)
            if stop_punct_ids
            else None
        )
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        try:
            out = self.model(
                input_ids=suf_ids,
                attention_mask=full_attn,
                position_ids=suf_pos,
                cache_position=prefill_cache_pos,
                past_key_values=kv,
                use_cache=True,
            )
            supports_cache_pos = True
        except TypeError:
            out = self.model(
                input_ids=suf_ids,
                attention_mask=full_attn,
                position_ids=suf_pos,
                past_key_values=kv,
                use_cache=True,
            )
            supports_cache_pos = False
        kv = out.past_key_values
        next_logits = out.logits[:, -1, :].float()

        generated: list[torch.Tensor] = []
        finished = torch.zeros((bs,), dtype=torch.bool, device=model_dev)

        for step_i in range(int(self.cfg.max_new_tokens)):
            scaled = next_logits / float(temperature)
            # Fast top-p sampling on active vocabulary top-128 slice (avoids full 262k sort!)
            top_k_fast = min(128, int(scaled.shape[-1]))
            top_vals, top_idx = torch.topk(scaled, k=top_k_fast, dim=-1)
            probs = torch.softmax(top_vals, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            mask = cumprobs > float(top_p)
            mask[:, 1:] = mask[:, :-1].clone()
            mask[:, 0] = False
            filtered = top_vals.masked_fill(mask, -1e9)
            sample_probs = torch.softmax(filtered, dim=-1)
            sampled_pos = torch.multinomial(sample_probs.cpu(), num_samples=1, generator=gen).to(model_dev)
            next_tok = top_idx.gather(-1, sampled_pos)  # (bs, 1)

            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)
            generated.append(next_tok)

            tok_flat = next_tok.squeeze(1)
            is_eos = (tok_flat.unsqueeze(1) == eos_ids_t.unsqueeze(0)).any(dim=1)
            finished = finished | is_eos
            if nl_id is not None:
                finished = finished | (tok_flat == nl_id)
            # Abbreviation-safe early stop once a full sentence completes
            if stop_punct_t is not None and step_i >= 11:
                is_punct = (tok_flat.unsqueeze(1) == stop_punct_t.unsqueeze(0)).any(dim=1) & (~finished)
                if bool(is_punct.any().item()):
                    gen_so_far = torch.cat(generated, dim=1)
                    for row_i in torch.nonzero(is_punct, as_tuple=False).reshape(-1).tolist():
                        dec_row = self.tokenizer.decode(gen_so_far[row_i], skip_special_tokens=True)
                        if _ends_with_complete_sentence(dec_row, min_words=self.cfg.soft_min_words):
                            finished[row_i] = True
            if bool(finished.all().item()):
                break

            full_attn = torch.cat([full_attn, (~finished).long().unsqueeze(1)], dim=1)
            next_pos = (full_attn.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            if supports_cache_pos:
                dec_cache_pos = torch.tensor(
                    [p_len + suf_len + step_i], dtype=torch.long, device=model_dev
                )
                out = self.model(
                    input_ids=next_tok,
                    attention_mask=full_attn,
                    position_ids=next_pos,
                    cache_position=dec_cache_pos,
                    past_key_values=kv,
                    use_cache=True,
                )
            else:
                out = self.model(
                    input_ids=next_tok,
                    attention_mask=full_attn,
                    position_ids=next_pos,
                    past_key_values=kv,
                    use_cache=True,
                )
            kv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

        if not generated:
            return [""] * bs
        gen_mat = torch.cat(generated, dim=1)
        return [
            self.tokenizer.decode(gen_mat[i], skip_special_tokens=True)
            for i in range(bs)
        ]

    def _fallback_variation(self, parent_text: str, op_name: str, rng: random.Random) -> str:
        """Clean fallback preserving exact natural prose if retries fail cleanliness bounds."""
        self.total_fallbacks += 1
        return parent_text

    def _fallback_copy(
        self,
        op_name: str,
        parent: PropositionGenome,
        rng: random.Random,
        *,
        tracker: PropositionIDTracker,
        generation: int,
    ) -> PropositionGenome:
        """The unchanged parent in the place of a child whose retry failed too."""
        child = PropositionGenome(
            genome_id=tracker.next_genome_id(),
            text=self._fallback_variation(parent.text, op_name, rng),
            parents=(parent.genome_id,),
            generation=int(generation),
            operator="fallback_copy",
            elaboration_depth=parent.elaboration_depth,
        )
        setattr(child, "_is_elitism_clone", True)  # an unmutated copy, for the lineage tracker of the engine
        return child

    def _emit(self, results: Sequence[PropositionGenome | None]) -> list[PropositionGenome]:
        """Count the operators of the genomes that leave the mutator and return these genomes."""
        out = [g for g in results if g is not None]
        for g in out:
            self.emitted_op_counts[g.operator] = self.emitted_op_counts.get(g.operator, 0) + 1
        return out

    def _validate_and_build_child(
        self,
        *,
        raw_text: str,
        op_name: str,
        pa: PropositionGenome,
        pb: PropositionGenome | None,
        tracker: PropositionIDTracker,
        generation: int,
    ) -> PropositionGenome | None:
        """Unified validation & depth computation shared identically by primary and retry paths."""
        cleaned = clean_generated_proposition(
            raw_text,
            min_words=self.cfg.min_words,
            max_words=self.cfg.max_words,
            soft_min_words=self.cfg.soft_min_words,
        )
        if cleaned is None:
            return None
        norm_clean = _normalize_for_dedup(cleaned)
        is_copy = norm_clean == _normalize_for_dedup(pa.text) or (
            pb is not None and norm_clean == _normalize_for_dedup(pb.text)
        )
        if is_copy:
            return None
        p_ids = (pa.genome_id, pb.genome_id) if pb is not None else (pa.genome_id,)
        depth = (
            min(6, pa.elaboration_depth + 1)
            if op_name == "elaborate_detail"
            else (
                min(6, max(pa.elaboration_depth, pb.elaboration_depth) + 1)
                if pb is not None
                else pa.elaboration_depth
            )
        )
        return PropositionGenome(
            genome_id=tracker.next_genome_id(),
            text=cleaned,
            parents=p_ids,
            generation=int(generation),
            operator=op_name,
            elaboration_depth=depth,
        )

    def apply_batch_mutations(
        self,
        requests: Sequence[tuple[str, PropositionGenome, PropositionGenome | None]],
        tracker: PropositionIDTracker,
        rng: random.Random,
        *,
        generation: int,
    ) -> list[PropositionGenome]:
        """Execute a heterogeneous batch of mutations grouped cleanly by operator prefix."""
        if not requests:
            return []

        n_req = len(requests)
        results: list[PropositionGenome | None] = [None] * n_req

        # Group indices by operator so each KV-cached prefix runs as one tight batch
        by_op: dict[str, list[int]] = {}
        for idx, (op_name, _pa, _pb) in enumerate(requests):
            by_op.setdefault(op_name, []).append(idx)

        for op_name, idxs in by_op.items():
            self.op_counts[op_name] = self.op_counts.get(op_name, 0) + len(idxs)
            suffixes = [
                self._format_suffix(
                    op_name,
                    requests[i][1].text,
                    requests[i][2].text if requests[i][2] is not None else None,
                )
                for i in idxs
            ]
            raw_outs = self._generate_batch_for_op(op_name, suffixes, rng, temperature_boost=0.0)
            self.total_generated += len(idxs)

            retry_positions: list[int] = []
            for local_j, req_i in enumerate(idxs):
                _, pa, pb = requests[req_i]
                child = self._validate_and_build_child(
                    raw_text=raw_outs[local_j],
                    op_name=op_name,
                    pa=pa,
                    pb=pb,
                    tracker=tracker,
                    generation=generation,
                )
                if child is not None:
                    self.total_clean_first_try += 1
                    results[req_i] = child
                else:
                    retry_positions.append(local_j)

            # Single lightweight retry strictly on malformed/copied subset using IDENTICAL validation
            if retry_positions and self.cfg.max_retries > 0:
                self.total_retries += len(retry_positions)
                retry_suffixes = [suffixes[j] for j in retry_positions]
                retry_outs = self._generate_batch_for_op(
                    op_name, retry_suffixes, rng, temperature_boost=0.12
                )
                for r_k, local_j in enumerate(retry_positions):
                    req_i = idxs[local_j]
                    _, pa, pb = requests[req_i]
                    child = self._validate_and_build_child(
                        raw_text=retry_outs[r_k],
                        op_name=op_name,
                        pa=pa,
                        pb=pb,
                        tracker=tracker,
                        generation=generation,
                    )
                    if child is None:
                        child = self._fallback_copy(op_name, pa, rng, tracker=tracker, generation=generation)
                    results[req_i] = child
            elif retry_positions:
                for local_j in retry_positions:
                    req_i = idxs[local_j]
                    pa = requests[req_i][1]
                    results[req_i] = self._fallback_copy(op_name, pa, rng, tracker=tracker, generation=generation)

        return self._emit(results)

    # Single-item convenience methods matching the 4 named Picbreeder operators
    def elaborate_detail(
        self, parent: PropositionGenome, tracker: PropositionIDTracker, rng: random.Random, *, generation: int = 1
    ) -> PropositionGenome:
        return self.apply_batch_mutations([("elaborate_detail", parent, None)], tracker, rng, generation=generation)[0]

    def conceptual_bridge(
        self,
        parent_a: PropositionGenome,
        parent_b: PropositionGenome,
        tracker: PropositionIDTracker,
        rng: random.Random,
        *,
        generation: int = 1,
    ) -> PropositionGenome:
        return self.apply_batch_mutations([("conceptual_bridge", parent_a, parent_b)], tracker, rng, generation=generation)[0]

    def domain_pivot(
        self, parent: PropositionGenome, tracker: PropositionIDTracker, rng: random.Random, *, generation: int = 1
    ) -> PropositionGenome:
        return self.apply_batch_mutations([("domain_pivot", parent, None)], tracker, rng, generation=generation)[0]

    def local_refine(
        self, parent: PropositionGenome, tracker: PropositionIDTracker, rng: random.Random, *, generation: int = 1
    ) -> PropositionGenome:
        return self.apply_batch_mutations([("local_refine", parent, None)], tracker, rng, generation=generation)[0]

    def stats_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.cfg.model_id,
            "total_generated": int(self.total_generated),
            "total_clean_first_try": int(self.total_clean_first_try),
            "clean_first_try_pct": round(
                100.0 * self.total_clean_first_try / max(1, self.total_generated), 2
            ),
            "total_retries": int(self.total_retries),
            "total_fallbacks": int(self.total_fallbacks),
            "kv_path_fallbacks": int(self.kv_path_fallbacks),
            "op_counts": dict(self.op_counts),
            "emitted_op_counts": dict(self.emitted_op_counts),
            "total_spares_used": int(self.total_spares_used),
            "cached_prefix_lengths": self.cached_prefix_lengths,
        }


# ---------------------------------------------------------------------------
# Localized Surgical Edit Helper (Phase 5 Continual-Edit Retention Benchmark)
# ---------------------------------------------------------------------------


def localized_proposition_edit(
    genome: PropositionGenome,
    replacement_text: str,
    *,
    tracker: PropositionIDTracker | None = None,
) -> PropositionGenome:
    """Apply a localized single-niche edit to one PropositionGenome without touching others."""
    gid = tracker.next_genome_id() if tracker is not None else (genome.genome_id + 100000)
    return PropositionGenome(
        genome_id=gid,
        text=str(replacement_text).strip(),
        parents=(genome.genome_id,),
        generation=genome.generation + 1,
        operator="localized_edit",
        elaboration_depth=genome.elaboration_depth,
        ancestry_tags=set(genome.ancestry_tags),
        is_burst_refined=genome.is_burst_refined,
    )


# ---------------------------------------------------------------------------
# Unified 4-Operator KV-Batched BaseLLMMutator
# ---------------------------------------------------------------------------


class UnifiedBatchLLMMutator(BaseLLMMutator):
    """Batched Gemma-3-270M mutator uniting all 4 Picbreeder operators into 1 KV batch.

    Reuses the exact ``google/gemma-3-270m`` weights, exact ``MUTATION_OPERATOR_PREFIXES``
    (zero target-concept leakage), exact top-p/temperature sampling, and exact
    ``clean_generated_proposition`` filter while eliminating 4x sequential operator loops
    and 4x small-batch retry overhead on CPU via native HF ``DynamicCache.batch_select_indices``
    plus dynamic active-row pruning as sentences finish.

    With ``config.retry_own_request`` a request whose text fails is repeated once, and a second failure copies the
    parent, by the rules of ``BaseLLMMutator``. Its samples differ from those of ``BaseLLMMutator`` (one padded batch
    and one random stream). By default it also stops at any ``.!?`` token from the twelfth on, and the base class only at
    a complete sentence; ``config.unified_sentence_stop`` takes the base rule. Without ``retry_own_request`` the batch holds a quarter more requests, drawn at random, whose
    texts fill the slots that fail (runs stored before 2026-12-23).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._op_order: tuple[str, ...] = tuple(MUTATION_OPERATOR_PREFIXES.keys())
        self._op_to_idx: dict[str, int] = {op: i for i, op in enumerate(self._op_order)}
        self._unified_pfx_kv: Any | None = None
        self._unified_pfx_attn: torch.Tensor | None = None
        self._unified_max_p: int = 0
        self._stop_punct_t: torch.Tensor | None = None

        if self.model is not None and self.tokenizer is not None:
            self._precompute_unified_prefix_kv()
            stop_ids: set[int] = set()
            for p_ch in (".", "!", "?"):
                pids = self.tokenizer.encode(p_ch, add_special_tokens=False)
                if pids:
                    stop_ids.add(int(pids[-1]))
            self._stop_punct_t = torch.tensor(sorted(stop_ids), dtype=torch.long) if stop_ids else None

    @classmethod
    def from_pretrained(cls, config: LLMMutatorConfig | None = None) -> "UnifiedBatchLLMMutator":
        cfg = config or LLMMutatorConfig()
        torch.set_num_threads(int(cfg.num_threads))
        dtype = torch.bfloat16 if cfg.cpu_bf16 else torch.float32
        tok = AutoTokenizer.from_pretrained(cfg.model_id, local_files_only=cfg.local_files_only)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=cfg.local_files_only,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return cls(model=model, tokenizer=tok, config=cfg)

    @torch.inference_mode()
    def _precompute_unified_prefix_kv(self) -> None:
        assert self.model is not None and self.tokenizer is not None
        pfx_texts = [MUTATION_OPERATOR_PREFIXES[op] for op in self._op_order]
        enc = self.tokenizer(pfx_texts, return_tensors="pt", padding=True, add_special_tokens=True)
        pfx_ids = enc["input_ids"]
        pfx_attn = enc["attention_mask"]
        pfx_pos = (pfx_attn.cumsum(dim=1) - 1).clamp_min(0)
        model_dev = next(self.model.parameters()).device
        pfx_ids, pfx_attn, pfx_pos = pfx_ids.to(model_dev), pfx_attn.to(model_dev), pfx_pos.to(model_dev)
        out = self.model(
            input_ids=pfx_ids,
            attention_mask=pfx_attn,
            position_ids=pfx_pos,
            use_cache=True,
        )
        self._unified_pfx_kv = out.past_key_values
        self._unified_pfx_attn = pfx_attn
        self._unified_max_p = int(pfx_ids.shape[1])

    @torch.inference_mode()
    def _generate_unified_batch(
        self,
        op_names: Sequence[str],
        suffixes: Sequence[str],
        *,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[str]:
        if not suffixes:
            return []
        assert (
            self.model is not None
            and self.tokenizer is not None
            and self._unified_pfx_kv is not None
            and self._unified_pfx_attn is not None
        )
        n_total = len(suffixes)
        model_dev = self._unified_pfx_attn.device
        op_idxs = torch.tensor([self._op_to_idx[op] for op in op_names], dtype=torch.long, device=model_dev)

        bkv = copy.deepcopy(self._unified_pfx_kv)
        bkv.batch_select_indices(op_idxs)

        se = self.tokenizer(
            list(suffixes),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        suf_ids = se["input_ids"].to(model_dev)
        suf_attn = se["attention_mask"].to(model_dev)

        full_attn = torch.cat([self._unified_pfx_attn.index_select(0, op_idxs), suf_attn], dim=1)
        pos_ids = (full_attn.cumsum(dim=1) - 1).clamp_min(0)
        suf_pos = pos_ids[:, self._unified_max_p :]
        cur_pos = pos_ids[:, -1:] + 1

        raw_eos = self.tokenizer.eos_token_id
        eos_list = list(raw_eos) if isinstance(raw_eos, (list, tuple)) else [1 if raw_eos is None else raw_eos]
        eos_id = int(eos_list[0])
        more_eos = [int(x) for x in eos_list[1:]]
        stop_punct_t = None if self._stop_punct_t is None else self._stop_punct_t.to(model_dev)
        nl_id = self._newline_token_id
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        out = self.model(
            input_ids=suf_ids,
            attention_mask=full_attn,
            position_ids=suf_pos,
            past_key_values=bkv,
            use_cache=True,
        )
        bkv = out.past_key_values
        next_logits = out.logits[:, -1, :].float()

        active_orig: list[int] = list(range(n_total))
        gen_tokens: list[list[int]] = [[] for _ in range(n_total)]
        cur_finished = torch.zeros((n_total,), dtype=torch.bool, device=model_dev)

        for step_i in range(int(self.cfg.max_new_tokens)):
            cur_bs = len(active_orig)
            scaled = next_logits / float(temperature)
            top_k_fast = min(128, int(scaled.shape[-1]))
            top_vals, top_idx = torch.topk(scaled, k=top_k_fast, dim=-1)
            probs = torch.softmax(top_vals, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            mask = cumprobs > float(top_p)
            mask[:, 1:] = mask[:, :-1].clone()
            mask[:, 0] = False
            filtered = top_vals.masked_fill(mask, -1e9)
            sample_probs = torch.softmax(filtered, dim=-1)
            sampled_pos = torch.multinomial(sample_probs.cpu(), num_samples=1, generator=gen).to(model_dev)
            next_tok = top_idx.gather(-1, sampled_pos)  # (cur_bs, 1)

            next_tok = torch.where(cur_finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)
            tok_flat = next_tok.squeeze(1)
            tok_list = tok_flat.tolist()
            done_list = cur_finished.tolist()
            for loc_j, orig_i in enumerate(active_orig):
                if not done_list[loc_j]:
                    gen_tokens[orig_i].append(int(tok_list[loc_j]))

            cur_finished = cur_finished | (tok_flat == eos_id)
            for other_eos in more_eos:
                cur_finished = cur_finished | (tok_flat == other_eos)
            if nl_id is not None:
                cur_finished = cur_finished | (tok_flat == nl_id)
            if stop_punct_t is not None and step_i >= 11:
                is_punct = (tok_flat.unsqueeze(1) == stop_punct_t.unsqueeze(0)).any(dim=1)
                if self.cfg.unified_sentence_stop:
                    for loc_j in torch.nonzero(is_punct & ~cur_finished, as_tuple=False).reshape(-1).tolist():
                        decoded = self.tokenizer.decode(gen_tokens[active_orig[loc_j]], skip_special_tokens=True)
                        is_punct[loc_j] = _ends_with_complete_sentence(decoded, min_words=self.cfg.soft_min_words)
                cur_finished = cur_finished | is_punct
            if bool(cur_finished.all().item()):
                break

            # Dynamic active-row pruning: mathematically identical while eliminating dead-row CPU decode!
            n_rem = int((~cur_finished).sum().item())
            if step_i >= 11 and n_rem < cur_bs and (cur_bs - n_rem) >= max(2, cur_bs // 4):
                keep_local = torch.nonzero(~cur_finished, as_tuple=False).reshape(-1)
                bkv.batch_select_indices(keep_local)
                full_attn = full_attn.index_select(0, keep_local)
                cur_pos = cur_pos.index_select(0, keep_local)
                next_tok = next_tok.index_select(0, keep_local)
                active_orig = [active_orig[j] for j in keep_local.tolist()]
                cur_finished = torch.zeros((len(active_orig),), dtype=torch.bool, device=model_dev)

            full_attn = torch.cat([full_attn, (~cur_finished).long().unsqueeze(1)], dim=1)
            out = self.model(
                input_ids=next_tok,
                attention_mask=full_attn,
                position_ids=cur_pos,
                past_key_values=bkv,
                use_cache=True,
            )
            bkv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()
            cur_pos = cur_pos + 1

        return [
            self.tokenizer.decode(toks, skip_special_tokens=True) if toks else ""
            for toks in gen_tokens
        ]

    def apply_batch_mutations(
        self,
        requests: Sequence[tuple[str, PropositionGenome, PropositionGenome | None]],
        tracker: PropositionIDTracker,
        rng: random.Random,
        *,
        generation: int,
    ) -> list[PropositionGenome]:
        if not requests:
            return []
        if self._custom_generate_fn is not None or self._unified_pfx_kv is None:
            return super().apply_batch_mutations(requests, tracker, rng, generation=generation)
        if self.cfg.retry_own_request:
            return self._apply_with_own_retries(requests, tracker, rng, generation=generation)

        n_req = len(requests)
        req_list = list(requests)
        # Single-pass 1.25x oversampling avoids most of the small, slow retry batches. A spare is recorded with its own
        # parents and operator, so the mix of parents and operators changes by the slots that it fills.
        extra_reqs: list[tuple[str, PropositionGenome, PropositionGenome | None]] = []
        if n_req >= 4 and self.cfg.max_retries > 0:
            n_extra = max(2, int(math.ceil(0.25 * n_req)))
            for _ in range(n_extra):
                extra_reqs.append(rng.choice(req_list))
        all_reqs = req_list + extra_reqs

        op_names = [req[0] for req in all_reqs]
        for op_n in op_names[:n_req]:
            self.op_counts[op_n] = self.op_counts.get(op_n, 0) + 1
        suffixes = [
            self._format_suffix(
                req[0],
                req[1].text,
                req[2].text if req[2] is not None else None,
            )
            for req in all_reqs
        ]
        seed1 = rng.randrange(1, 2**31 - 1)
        raw_outs = self._generate_unified_batch(
            op_names,
            suffixes,
            temperature=max(0.2, float(self.cfg.temperature)),
            top_p=float(self.cfg.top_p),
            seed=seed1,
        )
        self.total_generated += n_req

        def _make_genome(
            op_name: str, pa: PropositionGenome, pb: PropositionGenome | None, text: str
        ) -> PropositionGenome:
            p_ids = (pa.genome_id, pb.genome_id) if pb is not None else (pa.genome_id,)
            depth = (
                min(6, pa.elaboration_depth + 1)
                if op_name == "elaborate_detail"
                else (
                    min(6, max(pa.elaboration_depth, pb.elaboration_depth) + 1)
                    if pb is not None
                    else pa.elaboration_depth
                )
            )
            return PropositionGenome(
                genome_id=tracker.next_genome_id(),
                text=text,
                parents=p_ids,
                generation=int(generation),
                operator=op_name,
                elaboration_depth=depth,
            )

        # Collect clean spares from the oversampled tail first
        spares_by_op: dict[str, list[PropositionGenome]] = {}
        spares_any: list[PropositionGenome] = []
        for j in range(n_req, len(all_reqs)):
            op_name, pa, pb = all_reqs[j]
            cleaned = clean_generated_proposition(
                raw_outs[j],
                min_words=self.cfg.min_words,
                max_words=self.cfg.max_words,
                soft_min_words=self.cfg.soft_min_words,
            )
            is_copy = cleaned is not None and _normalize_for_dedup(cleaned) == _normalize_for_dedup(pa.text)
            if cleaned is not None and not is_copy:
                g_sp = _make_genome(op_name, pa, pb, cleaned)
                spares_by_op.setdefault(op_name, []).append(g_sp)
                spares_any.append(g_sp)

        used_spare_ids: set[int] = set()
        results: list[PropositionGenome | None] = [None] * n_req
        retry_idxs: list[int] = []

        for i in range(n_req):
            op_name, pa, pb = req_list[i]
            cleaned = clean_generated_proposition(
                raw_outs[i],
                min_words=self.cfg.min_words,
                max_words=self.cfg.max_words,
                soft_min_words=self.cfg.soft_min_words,
            )
            is_copy = cleaned is not None and _normalize_for_dedup(cleaned) == _normalize_for_dedup(pa.text)
            if cleaned is not None and not is_copy:
                self.total_clean_first_try += 1
                results[i] = _make_genome(op_name, pa, pb, cleaned)
            else:
                # Fill cleanly from oversampled same-operator spare (preserving spare's exact parent lineage!)
                picked: PropositionGenome | None = None
                for cand in spares_by_op.get(op_name, []):
                    if cand.genome_id not in used_spare_ids:
                        picked = cand
                        break
                if picked is None:
                    for cand in spares_any:
                        if cand.genome_id not in used_spare_ids:
                            picked = cand
                            break
                if picked is not None:
                    used_spare_ids.add(picked.genome_id)
                    self.total_spares_used += 1
                    self.total_clean_first_try += 1
                    results[i] = picked
                else:
                    retry_idxs.append(i)

        if retry_idxs and self.cfg.max_retries > 0:
            self.total_retries += len(retry_idxs)
            r_ops = [op_names[i] for i in retry_idxs]
            r_sufs = [suffixes[i] for i in retry_idxs]
            seed2 = rng.randrange(1, 2**31 - 1)
            retry_outs = self._generate_unified_batch(
                r_ops,
                r_sufs,
                temperature=max(0.2, float(self.cfg.temperature) + 0.12),
                top_p=float(self.cfg.top_p),
                seed=seed2,
            )
            for r_k, req_i in enumerate(retry_idxs):
                op_name, pa, pb = req_list[req_i]
                cleaned = clean_generated_proposition(
                    retry_outs[r_k],
                    min_words=self.cfg.min_words,
                    max_words=self.cfg.max_words,
                    soft_min_words=self.cfg.soft_min_words,
                )
                if cleaned is None:
                    cleaned = self._fallback_variation(pa.text, op_name, rng)
                results[req_i] = _make_genome(op_name, pa, pb, cleaned)
        elif retry_idxs:
            for req_i in retry_idxs:
                op_name, pa, pb = req_list[req_i]
                cleaned = self._fallback_variation(pa.text, op_name, rng)
                results[req_i] = _make_genome(op_name, pa, pb, cleaned)

        return self._emit(results)

    def _apply_with_own_retries(
        self,
        requests: Sequence[tuple[str, PropositionGenome, PropositionGenome | None]],
        tracker: PropositionIDTracker,
        rng: random.Random,
        *,
        generation: int,
    ) -> list[PropositionGenome]:
        """One batch with every request, then one with the requests that failed; a second failure copies the parent."""
        results: list[PropositionGenome | None] = [None] * len(requests)
        failed = list(range(len(requests)))
        self.total_generated += len(requests)
        for op_name, _, _ in requests:
            self.op_counts[op_name] = self.op_counts.get(op_name, 0) + 1

        for boost in (0.0, 0.12) if self.cfg.max_retries > 0 else (0.0,):
            if not failed:
                break
            if boost > 0.0:
                self.total_retries += len(failed)
            raw_outs = self._generate_unified_batch(
                [requests[i][0] for i in failed],
                [
                    self._format_suffix(op, pa.text, pb.text if pb is not None else None)
                    for op, pa, pb in (requests[i] for i in failed)
                ],
                temperature=max(0.2, float(self.cfg.temperature) + boost),
                top_p=float(self.cfg.top_p),
                seed=rng.randrange(1, 2**31 - 1),
            )
            for i, raw_text in zip(failed, raw_outs, strict=True):
                op_name, pa, pb = requests[i]
                results[i] = self._validate_and_build_child(
                    raw_text=raw_text, op_name=op_name, pa=pa, pb=pb, tracker=tracker, generation=generation
                )
            failed = [i for i in failed if results[i] is None]
            if boost == 0.0:
                self.total_clean_first_try += len(requests) - len(failed)

        for i in failed:
            op_name, pa, _ = requests[i]
            results[i] = self._fallback_copy(op_name, pa, rng, tracker=tracker, generation=generation)
        return self._emit(results)


# ---------------------------------------------------------------------------
# Decoupled Track2SubstrateHooks Builder for Track2CascadingRunner
# ---------------------------------------------------------------------------


def build_llm_mutator_hooks(
    mutator: BaseLLMMutator,
    *,
    seed_pool: Sequence[str] = DEFAULT_NEUTRAL_SEEDS,
    outer_op_weights: tuple[tuple[str, float], ...] = (
        ("elaborate_detail", 0.35),
        ("domain_pivot", 0.35),
        ("conceptual_bridge", 0.20),
        ("local_refine", 0.10),
    ),
    burst_op_weights: tuple[tuple[str, float], ...] = (
        ("local_refine", 0.65),
        ("elaborate_detail", 0.35),
    ),
) -> tuple[Track2SubstrateHooks, PropositionIDTracker]:
    """Build decoupled ``Track2SubstrateHooks`` plugging ``BaseLLMMutator`` into ``Track2CascadingRunner``."""
    tracker = PropositionIDTracker(start_id=1)
    seeds_clean = [str(s).strip() for s in seed_pool if str(s).strip()]
    if not seeds_clean:
        raise ValueError("seed_pool must be non-empty.")

    def _pick_op(rng: random.Random, weights: Sequence[tuple[str, float]]) -> str:
        tot = sum(w for _, w in weights)
        r = rng.random() * tot
        acc = 0.0
        for name, w in weights:
            acc += w
            if r <= acc:
                return name
        return weights[-1][0]

    def init_population(pop_size: int, rng: random.Random) -> list[PropositionGenome]:
        indices = list(range(len(seeds_clean)))
        rng.shuffle(indices)
        pop: list[PropositionGenome] = []
        for i in range(int(pop_size)):
            txt = seeds_clean[indices[i % len(indices)]]
            pop.append(
                PropositionGenome(
                    genome_id=tracker.next_genome_id(),
                    text=txt,
                    parents=(),
                    generation=0,
                    operator="init",
                    elaboration_depth=1,
                )
            )
        # If pop_size exceeds seed_pool, mutate extra slots cleanly via domain_pivot
        if int(pop_size) > len(seeds_clean):
            extra_reqs = [
                ("domain_pivot", pop[j % len(seeds_clean)], None)
                for j in range(len(seeds_clean), int(pop_size))
            ]
            mutated = mutator.apply_batch_mutations(extra_reqs, tracker, rng, generation=0)
            pop[len(seeds_clean) :] = mutated
        return pop[: int(pop_size)]

    def realize_batch(genomes: Sequence[PropositionGenome]) -> list[str]:
        return [str(g.text) for g in genomes]

    def reproduce(
        parents: Sequence[PropositionGenome],
        parent_scores: Sequence[float],
        pop_size: int,
        rng: random.Random,
        *,
        generation: int = 1,
        elitism: int = 2,
        branch_parents: Sequence[PropositionGenome] | None = None,
        injected_genomes: Sequence[PropositionGenome] | None = None,
    ) -> list[PropositionGenome]:
        next_pop: list[PropositionGenome] = []

        # 1. Preserve burst-feedback / injected genomes first (preserving exact parent_ids for lineage!)
        if injected_genomes:
            for g in injected_genomes:
                if len(next_pop) < int(pop_size):
                    next_pop.append(g.clone())

        # 2. Top outer elitism clones (ranked by parent_scores)
        order = sorted(range(len(parents)), key=lambda i: float(parent_scores[i]), reverse=True)
        n_elites = min(int(elitism), len(order), max(0, int(pop_size) - len(next_pop)))
        for k in range(n_elites):
            p = parents[order[k]]
            elite = p.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(p.genome_id,),
                generation=int(generation),
                is_burst_refined=False,
            )
            setattr(elite, "_is_elitism_clone", True)  # an unmutated copy, for the lineage tracker of the engine
            next_pop.append(elite)

        rem = max(0, int(pop_size) - len(next_pop))
        if rem == 0:
            return next_pop[: int(pop_size)]

        reqs: list[tuple[str, PropositionGenome, PropositionGenome | None]] = []

        # 3. Picbreeder under-explored niche branching (domain_pivot / elaborate_detail from stepping stones!)
        if branch_parents:
            for bp in branch_parents:
                if len(reqs) >= rem:
                    break
                b_op = "domain_pivot" if rng.random() < 0.65 else "elaborate_detail"
                reqs.append((b_op, bp, None))

        # 4. Remaining outer offspring via balanced 4-operator Picbreeder mix
        pool = list(parents) + (list(branch_parents) if branch_parents else [])
        while len(reqs) < rem:
            op = _pick_op(rng, outer_op_weights)
            pa = rng.choice(pool)
            if op == "conceptual_bridge" and len(pool) >= 2:
                pb = rng.choice(pool)
                if pb.genome_id == pa.genome_id:
                    pb = pool[(pool.index(pa) + 1) % len(pool)]
                reqs.append(("conceptual_bridge", pa, pb))
            else:
                if op == "conceptual_bridge":
                    op = "elaborate_detail"
                reqs.append((op, pa, None))

        children = mutator.apply_batch_mutations(reqs, tracker, rng, generation=int(generation))
        next_pop.extend(children)
        return next_pop[: int(pop_size)]

    def mutate_burst(
        source: PropositionGenome,
        pop_size: int,
        rng: random.Random,
        *,
        generation: int = 0,
        burst_id: int = 0,
    ) -> list[PropositionGenome]:
        """Initialize an isolated fast-timescale refinement clade (zero concept-name leakage!)."""
        clade: list[PropositionGenome] = [
            source.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(source.genome_id,),
                generation=int(generation),
                is_burst_refined=False,
            )
        ]
        n_mut = max(0, int(pop_size) - 1)
        reqs = [(_pick_op(rng, burst_op_weights), source, None) for _ in range(n_mut)]
        clade.extend(mutator.apply_batch_mutations(reqs, tracker, rng, generation=int(generation)))
        return clade[: int(pop_size)]

    def reproduce_burst(
        parents: Sequence[PropositionGenome],
        parent_scores: Sequence[float],
        pop_size: int,
        rng: random.Random,
        *,
        generation: int = 1,
        elitism: int = 2,
        branch_parents: Sequence[PropositionGenome] | None = None,
        injected_genomes: Sequence[PropositionGenome] | None = None,
    ) -> list[PropositionGenome]:
        next_pop: list[PropositionGenome] = []
        if injected_genomes:
            for g in injected_genomes:
                if len(next_pop) < int(pop_size):
                    next_pop.append(
                        g.clone(
                            new_genome_id=tracker.next_genome_id(),
                            parents=(g.genome_id,),
                            generation=int(generation),
                            is_burst_refined=False,
                        )
                    )
        rem = max(0, int(pop_size) - len(next_pop))
        reqs: list[tuple[str, PropositionGenome, PropositionGenome | None]] = []
        while len(reqs) < rem:
            op = _pick_op(rng, burst_op_weights)
            pa = rng.choice(parents)
            reqs.append((op, pa, None))
        next_pop.extend(mutator.apply_batch_mutations(reqs, tracker, rng, generation=int(generation)))
        return next_pop[: int(pop_size)]

    def rebase_burst_elite(
        burst_elite: PropositionGenome,
        source: PropositionGenome,
        *,
        generation: int,
        burst_id: int,
    ) -> PropositionGenome:
        rebased = burst_elite.clone(
            new_genome_id=tracker.next_genome_id(),
            parents=(source.genome_id,),
            generation=int(generation),
            is_burst_refined=True,
        )
        return rebased

    def make_burst_feedback(
        rebased_elite: PropositionGenome,
        outer_winners: Sequence[PropositionGenome],
        rng: random.Random,
        *,
        n_children: int = 3,
        n_crossovers: int = 2,
        include_exact: bool = True,
        generation: int = 1,
    ) -> list[PropositionGenome]:
        """Close the cascading loop: inject burst elite + exaptation pivots + conceptual bridges!"""
        injected: list[PropositionGenome] = []
        if include_exact:
            injected.append(rebased_elite.clone())

        reqs: list[tuple[str, PropositionGenome, PropositionGenome | None]] = []
        for k in range(max(0, int(n_children))):
            # Alternate domain_pivot and elaborate_detail so burst elites seed outer cross-concept cascades!
            op = "domain_pivot" if (k % 2 == 0) else "elaborate_detail"
            reqs.append((op, rebased_elite, None))
        if outer_winners and int(n_crossovers) > 0:
            for _ in range(int(n_crossovers)):
                partner = rng.choice(outer_winners)
                reqs.append(("conceptual_bridge", rebased_elite, partner))

        if reqs:
            children = mutator.apply_batch_mutations(reqs, tracker, rng, generation=int(generation))
            injected.extend(children)
        return injected

    hooks = Track2SubstrateHooks(
        init_population=init_population,
        reproduce=reproduce,
        realize_batch=realize_batch,
        mutate_burst=mutate_burst,
        reproduce_burst=reproduce_burst,
        rebase_burst_elite=rebase_burst_elite,
        make_burst_feedback=make_burst_feedback,
    )
    return hooks, tracker


__all__ = [
    "BaseLLMMutator",
    "DEFAULT_NEUTRAL_SEEDS",
    "LLMMutatorConfig",
    "MUTATION_OPERATOR_PREFIXES",
    "PropositionGenome",
    "PropositionIDTracker",
    "build_llm_mutator_hooks",
    "clean_generated_proposition",
    "count_proposition_words",
    "localized_proposition_edit",
    "split_proposition_clauses",
    "verify_zero_prompt_trigger_leakage",
]

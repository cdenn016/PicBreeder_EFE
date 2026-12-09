"""Subword, Morphological & Formatting SAE Concept Scrubber (Track 2A Deepity Cure).

Filters residual non-semantic features from Phase-0's curated ``M = 256`` SAE bank
(such as continuation suffixes ``ing/ancers/ocking``, headless BPE fragments
``obarb/usiness/actory/cellent``, citation/code/markup tokens ``Ref/Bus/ISBN/UTF``,
profanity, and generic discourse fillers) to yield a clean ``M_clean`` (~64-128)
genuinely semantic concept dictionary.

Supports both:
  1. Standalone lexical/morphological scrubbing directly on ``CuratedConceptBank``
     (fast, zero-LLM-dependency, ideal for unit tests); and
  2. Live raw logit-lens boundary verification via an ``LLMTeacherSAEEncoder``
     (verifies true SentencePiece/BPE word-initial leading space on ``W_dec``
     promoted tokens so continuation subwords are rejected by construction).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    DiffMeanProbeBank,
    ENGLISH_STOPWORDS,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

_ALPHA_ONLY_RE = re.compile(r"^[A-Za-z]+$")
_TRIPLE_CHAR_RE = re.compile(r"(.)\1\1")

# Generic discourse/meta adverbs, verbs, and vague function words that activate
# indiscriminately on ordinary English prose rather than specific semantic domains.
GENERIC_DISCOURSE_FILLERS: frozenset[str] = frozenset(
    {
        "called", "known", "located", "situated", "exists", "ensues", "occurs",
        "emerges", "relating", "pertaining", "related", "associated", "containing",
        "detailing", "usually", "often", "oftentimes", "mainly", "mostly",
        "primarily", "necessarily", "likely", "chances", "follow", "follows",
        "except", "excepting", "thing", "things", "kind", "kinds", "sort",
        "amount", "example", "examples", "item", "items", "list", "lists",
        "value", "values", "time", "times", "able", "aware", "willing", "wide",
        "late", "half", "halfway", "midway", "lack", "true", "false", "null",
        "none", "addition", "additions", "response", "responses", "described",
        "outlined", "specified", "indicated", "affected", "accept", "accepting",
        "accepts", "extensively", "directly", "intensively", "unsurprisingly",
        "notably", "incidentally", "correspondingly", "ridiculously", "somewhat",
        "possible", "ever", "available", "suitable", "popularly", "interested",
        "thankful", "terribly", "horribly", "insanely", "weird", "upto",
        "atleast", "equipments", "inbuilt", "irrespective", "kinda", "gonna",
        "wanna", "gotta", "other", "same", "such", "many", "much", "different",
        "various", "certain", "particular", "general", "specific", "several",
    }
)

# Code, markup, web/UI formatting, citation abbreviations, and profanity/slang.
CODE_FORMAT_AND_MARKUP: frozenset[str] = frozenset(
    {
        "ref", "refs", "bus", "html", "http", "https", "url", "urls", "json",
        "xml", "yaml", "css", "sql", "utf", "unicode", "ascii", "isbn", "issn",
        "doi", "pdf", "svg", "png", "jpg", "jpeg", "gif", "csv", "tsv", "api",
        "sdk", "cli", "gui", "cpu", "gpu", "ram", "rom", "var", "def", "func",
        "int", "str", "bool", "void", "enum", "struct", "class", "import",
        "return", "print", "username", "usernames", "password", "passwords",
        "login", "logout", "email", "emails", "spam", "wiki", "wikipedia",
        "href", "src", "div", "span", "tbody", "thead", "align", "width",
        "height", "font", "pixel", "pixels", "click", "button", "checkbox",
        "dropdown", "navbar", "sidebar", "footer", "header", "template",
        "placeholder", "default", "undefined", "error", "errors", "warning",
        "debug", "exception", "traceback", "localhost", "regex", "sub",
        "subordinate", "draft", "drafts", "lock", "lockwood", "records",
        "listing", "paperback", "podcast", "podcasts", "teaser", "preview",
        "previews", "leaked",
        # Profanity / informal slang
        "fuck", "fucked", "fucking", "shit", "damn", "bitch", "crap",
        "asshole", "bastard",
    }
)

# Morphological suffixes, inflectional/derivational affixes, headless BPE fragments,
# and bound multiword-completion fragments (e.g. "New [York/Zealand]", "new[comers]").
MORPHOLOGICAL_AFFIXES_AND_FRAGMENTS: frozenset[str] = frozenset(
    {
        "ing", "ings", "tion", "sion", "ment", "ness", "able", "ible", "ance",
        "ence", "ancy", "ency", "ally", "ary", "aries", "ery", "ory", "ous",
        "ious", "ive", "ative", "itive", "ize", "ise", "ful", "less", "ship",
        "hood", "ward", "wise", "ers", "ors", "ist", "ism", "ity", "ical",
        "outs", "aways", "naire", "naires", "ancers", "ocking", "istered",
        "atory", "actory", "ashion", "inition", "cellent", "treme", "ponential",
        "posure", "emptive", "iminary", "vironment", "forcement", "obarb",
        "igma", "outube", "esterday", "usiness", "irthday", "ecause", "ruary",
        "asketball", "requent", "requently", "icle", "scape", "scaping",
        "pre", "anti", "non", "dis", "mis", "inter", "trans", "pseudo",
        "quasi", "proto", "multi", "semi", "mono", "poly", "meta", "para",
        # Bound compound/bigram completion tokens & lowercase proper-noun clusters
        "york", "zealand", "comers", "alex", "india", "france", "andrew", "english",
    }
)

# Common non-English foreign tokens occasionally promoted alongside English concepts.
FOREIGN_OR_NONWORD_TOKENS: frozenset[str] = frozenset(
    {
        "griech", "teknologi", "necessariamente", "necesariamente", "meestal",
        "jangan", "geeign", "excepto", "libros", "guerras", "lista", "liste",
        "pferde", "betroffen", "milliers", "instituciones", "schulen",
        "escuelas", "frase", "simbol", "descrito", "juventud", "fois",
        "famosa", "famoso", "representando", "stadion", "fokus",
    }
)


def _is_whole_semantic_word(
    token: str,
    *,
    min_len: int = 4,
    sp_vocab: set[str] | frozenset[str] | None = None,
    require_leading_space: bool = False,
) -> bool:
    """Return True iff ``token`` is a clean, whole, genuinely semantic English word.

    Rejects:
      - Tokens shorter than ``min_len`` (default 4, dropping ``ing``, ``Ref``, ``Bus``);
      - Non-alphabetic tokens, digits, punctuation, or triple-character junk (``yyyy``);
      - ALL-CAPS acronyms (``REF``, ``BUS``, ``ISBN``, ``UTF``) or camelCase markup;
      - English stopwords, generic discourse/meta fillers, code/markup/format tokens,
        profanity, and morphological suffix/headless-BPE fragments;
      - When ``require_leading_space=True`` (raw decoded logit-lens token), rejects
        any continuation subword lacking a leading word-boundary space (``" "`` or ``"▁"``);
      - When ``sp_vocab`` is supplied, requires the word-initial SentencePiece form
        ``"▁" + cleaned`` (or lowercase) to exist in the tokenizer vocabulary.
    """
    if not isinstance(token, str) or not token:
        return False

    has_leading_boundary = token.startswith((" ", "\u2581", "\u0120"))
    if require_leading_space and not has_leading_boundary:
        return False

    cleaned = token.replace("\u2581", " ").replace("\u0120", " ").strip()
    if len(cleaned) < int(min_len):
        return False
    if not _ALPHA_ONLY_RE.match(cleaned):
        return False

    # Require clean lowercase or clean Title-case (reject ALL-CAPS acronyms & camelCase)
    is_clean_case = cleaned.islower() or (cleaned[0].isupper() and cleaned[1:].islower())
    if not is_clean_case:
        return False

    tl = cleaned.lower()
    if _TRIPLE_CHAR_RE.search(tl):
        return False
    if (
        tl in ENGLISH_STOPWORDS
        or tl in GENERIC_DISCOURSE_FILLERS
        or tl in CODE_FORMAT_AND_MARKUP
        or tl in MORPHOLOGICAL_AFFIXES_AND_FRAGMENTS
        or tl in FOREIGN_OR_NONWORD_TOKENS
    ):
        return False

    if sp_vocab is not None:
        if ("\u2581" + cleaned) not in sp_vocab and ("\u2581" + tl) not in sp_vocab:
            return False

    return True


# Public alias matching both naming conventions
is_whole_semantic_word = _is_whole_semantic_word


def _approx_lemma(word: str) -> str:
    """Lightweight morphological normalizer strictly for counting distinct concept lemmas.

    Removes at most one suffix, then strips one trailing ``e`` from stems of length
    >= 4, so e-final stems collapse (``bridge``/``bridges`` -> ``bridg``;
    ``move``/``moved``/``moving``/``moves`` -> ``mov``). The verbal suffixes
    ``ed``/``ing``/``ings`` need a 3-character stem (4 for ``-eed`` words, so
    ``speed`` is not cut); all other suffixes need a 4-character stem. Over-merging
    only lowers the distinct-lemma count, which is the conservative direction for
    the single-lemma guard.
    """
    w = word.lower().strip()
    for suf in ("ations", "ation", "ities", "ments", "ness", "ings", "ing", "ies", "es", "ed", "ly", "s"):
        min_stem = 3 if suf in ("ings", "ing", "ed") else 4
        if suf == "ed" and w.endswith("eed"):
            min_stem = 4
        if len(w) >= len(suf) + min_stem and w.endswith(suf):
            if suf == "ies":
                return w[:-3] + "y"
            w = w[: -len(suf)]
            break
    if len(w) >= 4 and w.endswith("e"):
        w = w[:-1]
    return w


@dataclass(frozen=True)
class SAEScrubConfig:
    """Configuration for principled Track-2A SAE concept bank scrubbing."""

    min_word_len: int = 4
    top_k_tokens: int = 5
    min_whole_word_ratio: float = 0.80
    min_raw_boundary_hits: int = 3
    min_lowercase_semantic_words: int = 2
    min_distinct_lemmas: int = 2
    max_concepts: int | None = 128


@dataclass
class ScrubbedFeatureAudit:
    """Per-feature audit decision logged transparently for every original SAE latent."""

    orig_concept_idx: int
    sae_feature_id: int
    kept: bool
    top_tokens: list[str]
    raw_pieces: list[str] | None
    whole_word_ratio: float
    raw_boundary_hits: int
    lowercase_semantic_hits: int
    distinct_lemmas: int
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "orig_concept_idx": int(self.orig_concept_idx),
            "sae_feature_id": int(self.sae_feature_id),
            "kept": bool(self.kept),
            "top_tokens": list(self.top_tokens),
            "raw_pieces": list(self.raw_pieces) if self.raw_pieces is not None else None,
            "whole_word_ratio": round(float(self.whole_word_ratio), 4),
            "raw_boundary_hits": int(self.raw_boundary_hits),
            "lowercase_semantic_hits": int(self.lowercase_semantic_hits),
            "distinct_lemmas": int(self.distinct_lemmas),
            "reasons": list(self.reasons),
        }


@dataclass
class ScrubbedConceptReport:
    """Complete auditable summary of SAE concept scrubbing."""

    original_m: int
    clean_m: int
    scrubbed_count: int
    used_raw_logit_lens: bool
    kept_original_indices: list[int]
    kept_sae_ids: list[int]
    scrubbed_original_indices: list[int]
    scrubbed_sae_ids: list[int]
    reason_counts: dict[str, int]
    feature_audits: list[ScrubbedFeatureAudit]

    def to_dict(self, *, include_all_features: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "original_m": int(self.original_m),
            "clean_m": int(self.clean_m),
            "scrubbed_count": int(self.scrubbed_count),
            "retention_pct": round(100.0 * self.clean_m / max(1, self.original_m), 2),
            "used_raw_logit_lens": bool(self.used_raw_logit_lens),
            "kept_original_indices": list(self.kept_original_indices),
            "kept_sae_ids": list(self.kept_sae_ids),
            "scrubbed_original_indices": list(self.scrubbed_original_indices),
            "scrubbed_sae_ids": list(self.scrubbed_sae_ids),
            "reason_counts": dict(self.reason_counts),
        }
        if include_all_features:
            out["kept_features"] = [fa.to_dict() for fa in self.feature_audits if fa.kept]
            out["scrubbed_features"] = [fa.to_dict() for fa in self.feature_audits if not fa.kept]
        return out


def scrub_concept_bank(
    bank: CuratedConceptBank,
    *,
    config: SAEScrubConfig | None = None,
    encoder: Any | None = None,
    tokenizer: Any | None = None,
) -> tuple[CuratedConceptBank, ScrubbedConceptReport]:
    """Scrub subword, morphological, formatting, and non-semantic SAE features from ``bank``.

    Preserves ``neg_sae_indices``, ``neg_scales``, ``pos_diffmean_probes``, and
    ``neg_diffmean_probes`` untouched while narrowing ``pos_sae_indices`` to a
    clean, genuinely semantic ``M_clean`` concept bank.
    """
    cfg = config or SAEScrubConfig()
    m_orig = bank.num_pos_sae
    pos_ids = bank.pos_sae_indices.detach().cpu().long()
    pos_scales = bank.pos_scales.detach().cpu().float()
    pos_freqs = bank.pos_frequencies.detach().cpu().float()

    # Optional SentencePiece vocabulary for word-initial token boundary check
    sp_vocab: set[str] | None = None
    active_tok = tokenizer if tokenizer is not None else (
        getattr(encoder, "tokenizer", None) if encoder is not None else None
    )
    if active_tok is not None and hasattr(active_tok, "get_vocab"):
        try:
            v = active_tok.get_vocab()
            if isinstance(v, dict) and any(k.startswith("\u2581") for k in list(v.keys())[:500]):
                sp_vocab = set(v.keys())
        except Exception:
            sp_vocab = None

    # Optional raw logit-lens pieces directly from frozen W_dec (preserves leading spaces!)
    raw_pieces_by_idx: list[list[str]] | None = None
    used_raw_ll = False
    if (
        encoder is not None
        and getattr(encoder, "sae", None) is not None
        and getattr(encoder.sae, "W_dec", None) is not None
        and hasattr(encoder, "logit_lens_top_tokens")
        and m_orig > 0
    ):
        dec_vecs = encoder.sae.W_dec.detach().cpu().index_select(0, pos_ids)
        top_ids, _ = encoder.logit_lens_top_tokens(dec_vecs, top_k=cfg.top_k_tokens, batch_size=256)
        raw_pieces_by_idx = [
            [encoder.tokenizer.decode([int(tid)]) for tid in top_ids[i].tolist()]
            for i in range(m_orig)
        ]
        used_raw_ll = True

    kept_indices: list[int] = []
    scrubbed_indices: list[int] = []
    reason_counts: dict[str, int] = {}
    audits: list[ScrubbedFeatureAudit] = []

    for i in range(m_orig):
        fid = int(pos_ids[i].item())
        stored_toks = list(bank.pos_top_tokens[i][: cfg.top_k_tokens]) if i < len(bank.pos_top_tokens) else []
        raw_pcs = raw_pieces_by_idx[i] if raw_pieces_by_idx is not None else None

        eval_tokens = [p.replace("\u2581", " ").replace("\u0120", " ").strip() for p in raw_pcs] if raw_pcs is not None else stored_toks
        n_tok = max(1, len(eval_tokens))

        passing_words: list[str] = []
        raw_boundary_words: list[str] = []
        for tok_j, tok_str in enumerate(eval_tokens):
            ok_lex = _is_whole_semantic_word(
                tok_str,
                min_len=cfg.min_word_len,
                sp_vocab=sp_vocab,
                require_leading_space=False,
            )
            if ok_lex:
                passing_words.append(tok_str)
            if raw_pcs is not None:
                ok_raw = _is_whole_semantic_word(
                    raw_pcs[tok_j],
                    min_len=cfg.min_word_len,
                    sp_vocab=sp_vocab,
                    require_leading_space=True,
                )
                if ok_raw:
                    raw_boundary_words.append(tok_str)

        ratio = float(len(passing_words)) / float(n_tok)
        raw_hits = len(raw_boundary_words) if raw_pcs is not None else len(passing_words)
        ref_words = raw_boundary_words if raw_pcs is not None else passing_words
        lower_hits = sum(1 for w in ref_words if w.islower())
        distinct_lemmas = len({_approx_lemma(w) for w in passing_words})

        reasons: list[str] = []
        if len(eval_tokens) == 0:
            reasons.append("no_tokens")
        if ratio < float(cfg.min_whole_word_ratio) - 1e-9:
            reasons.append("low_whole_word_semantic_ratio")
        if raw_pcs is not None and raw_hits < int(cfg.min_raw_boundary_hits):
            reasons.append("continuation_subword_fragment")
        if lower_hits < int(cfg.min_lowercase_semantic_words):
            reasons.append("proper_noun_or_non_general_cluster")
        if distinct_lemmas < int(cfg.min_distinct_lemmas):
            reasons.append("single_lexical_token_collapse")

        keep = len(reasons) == 0
        if keep and cfg.max_concepts is not None and len(kept_indices) >= int(cfg.max_concepts):
            keep = False
            reasons.append("max_concepts_cap")

        if keep:
            kept_indices.append(i)
        else:
            scrubbed_indices.append(i)
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1

        audits.append(
            ScrubbedFeatureAudit(
                orig_concept_idx=i,
                sae_feature_id=fid,
                kept=keep,
                top_tokens=stored_toks if stored_toks else eval_tokens,
                raw_pieces=raw_pcs,
                whole_word_ratio=ratio,
                raw_boundary_hits=raw_hits,
                lowercase_semantic_hits=lower_hits,
                distinct_lemmas=distinct_lemmas,
                reasons=reasons,
            )
        )

    keep_t = torch.tensor(kept_indices, dtype=torch.long)
    new_stage_stats = dict(bank.stage_stats)
    new_stage_stats["sae_scrubber_orig_m"] = int(m_orig)
    new_stage_stats["sae_scrubber_clean_m"] = int(len(kept_indices))
    new_stage_stats["sae_scrubber_dropped"] = int(len(scrubbed_indices))
    new_stage_stats["sae_scrubber_used_raw_logit_lens"] = bool(used_raw_ll)

    clean_bank = CuratedConceptBank(
        pos_sae_indices=pos_ids.index_select(0, keep_t) if kept_indices else torch.empty((0,), dtype=torch.long),
        pos_scales=pos_scales.index_select(0, keep_t) if kept_indices else torch.empty((0,), dtype=torch.float32),
        pos_frequencies=pos_freqs.index_select(0, keep_t) if kept_indices else torch.empty((0,), dtype=torch.float32),
        pos_top_tokens=[list(bank.pos_top_tokens[i]) for i in kept_indices],
        neg_sae_indices=bank.neg_sae_indices.detach().cpu().long().clone(),
        neg_scales=bank.neg_scales.detach().cpu().float().clone(),
        pos_diffmean_probes=bank.pos_diffmean_probes,
        neg_diffmean_probes=bank.neg_diffmean_probes,
        stage_stats=new_stage_stats,
    )

    report = ScrubbedConceptReport(
        original_m=m_orig,
        clean_m=len(kept_indices),
        scrubbed_count=len(scrubbed_indices),
        used_raw_logit_lens=used_raw_ll,
        kept_original_indices=kept_indices,
        kept_sae_ids=[int(pos_ids[i].item()) for i in kept_indices],
        scrubbed_original_indices=scrubbed_indices,
        scrubbed_sae_ids=[int(pos_ids[i].item()) for i in scrubbed_indices],
        reason_counts=reason_counts,
        feature_audits=audits,
    )
    return clean_bank, report


def load_phase0_bank_readonly(
    pt_path: Path,
) -> tuple[FrozenWhiteningProjection, CuratedConceptBank, dict[str, Any]]:
    """Load Phase-0 frozen whitening projection & ``M=256`` concept bank strictly read-only."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    whitening = FrozenWhiteningProjection.from_state_dict(ckpt["whitening_state_dict"])
    cb_d = ckpt["concept_bank"]

    def _restore_dm(d: dict[str, Any] | None) -> DiffMeanProbeBank | None:
        if d is None:
            return None
        return DiffMeanProbeBank(
            names=tuple(d["names"]),
            directions=d["directions"].detach().cpu().float(),
            null_means=d["null_means"].detach().cpu().float(),
            null_stds=d["null_stds"].detach().cpu().float(),
            kappa=float(d["kappa"]),
            b0=float(d["b0"]),
        )

    bank = CuratedConceptBank(
        pos_sae_indices=cb_d["pos_sae_indices"].detach().cpu().long(),
        pos_scales=cb_d["pos_scales"].detach().cpu().float(),
        pos_frequencies=cb_d["pos_frequencies"].detach().cpu().float(),
        pos_top_tokens=[list(t) for t in cb_d["pos_top_tokens"]],
        neg_sae_indices=cb_d["neg_sae_indices"].detach().cpu().long(),
        neg_scales=cb_d["neg_scales"].detach().cpu().float(),
        pos_diffmean_probes=_restore_dm(cb_d.get("pos_diffmean_probes")),
        neg_diffmean_probes=_restore_dm(cb_d.get("neg_diffmean_probes")),
        stage_stats=dict(cb_d.get("stage_stats", {})),
    )
    meta = {
        "model_id": str(ckpt.get("model_id", "google/gemma-3-1b-pt")),
        "hook_layer": int(ckpt.get("hook_layer", 17)),
        "hook_site": str(ckpt.get("hook_site", "resid_post")),
        "d_model": int(ckpt.get("d_model", 1152)),
        "d_sae": int(ckpt.get("d_sae", 16384)),
        "num_pos_concepts": int(bank.total_pos_concepts),
        "num_neg_controls": int(bank.total_neg_controls),
        "whitening_d_out": int(whitening.d_out),
    }
    return whitening, bank, meta


def load_and_scrub_phase0_bank(
    pt_path: Path,
    *,
    config: SAEScrubConfig | None = None,
    encoder: Any | None = None,
    tokenizer: Any | None = None,
) -> tuple[FrozenWhiteningProjection, CuratedConceptBank, CuratedConceptBank, ScrubbedConceptReport, dict[str, Any]]:
    """Load Phase-0 bank read-only and return ``(whitening, raw_bank, clean_bank, report, meta)``."""
    whitening, raw_bank, meta = load_phase0_bank_readonly(pt_path)
    clean_bank, report = scrub_concept_bank(
        raw_bank, config=config, encoder=encoder, tokenizer=tokenizer
    )
    return whitening, raw_bank, clean_bank, report, meta


__all__ = [
    "CODE_FORMAT_AND_MARKUP",
    "FOREIGN_OR_NONWORD_TOKENS",
    "GENERIC_DISCOURSE_FILLERS",
    "MORPHOLOGICAL_AFFIXES_AND_FRAGMENTS",
    "SAEScrubConfig",
    "ScrubbedConceptReport",
    "ScrubbedFeatureAudit",
    "_is_whole_semantic_word",
    "is_whole_semantic_word",
    "load_and_scrub_phase0_bank",
    "load_phase0_bank_readonly",
    "scrub_concept_bank",
]

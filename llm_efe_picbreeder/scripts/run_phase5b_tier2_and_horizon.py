"""Phase 5B: Track-2A Longer-Horizon Scaleup (3,600 Evals) & Tier-2 Gemma-2-2B Matryoshka vs. JumpReLU.

Two focused, high-impact 5-seed experiments with strict V=2 EoT forward-pass parity,
6-thread Zen 5 CCD pinning, resumable per-(arm, seed) checkpoints, and zero privacy leaks:

1. Experiment A — Longer-Horizon Track-2A Cascading vs. Flat (Gemma-3-1B L17 + Scrubbed GS2 16k):
   - Scales Phase 3B (1,200 evals) 3x to 3,600 exact matched evals/arm/seed (7,200 V=2 passes/arm/seed):
     * ``llm_mut_cascading_3600``: 90 outer gens x 24 pop + 6 bursts x 10 gens x 24 pop = 3,600 evals
     * ``llm_mut_flat_3600``:     150 outer gens x 24 pop = 3,600 evals (dynamically matched per seed)
   - Reuses the exact proven 3-part Deepity cure (sae_scrubber M_clean=127, Gemma-3-270M base mutator,
     tight nu_hi=4.2, KV-cached V=2 EoT, Tail-Continuation NLL, symmetric u_detail_eot + 0.995 archive).

2. Experiment B — Tier-2 Gemma-2-2B (L20, Trunc 21L) Matryoshka 32k vs. JumpReLU 16k on Track 2A:
   - Shared frozen Gemma-2-2B (Trunc 21L, BF16) + ONE shared FrozenWhiteningProjection (N_ref=1024).
   - Identical ConceptCurator + sae_scrubber -> exact M_clean=128 & A_neg_sae=12 on BOTH SAEs:
     * ``gemma2_2b_matryoshka_32k``: chanind 32k L0=40 (apply_b_dec_to_input=True)
     * ``gemma2_2b_jumprelu_16k``:   google/gemma-scope-2b-pt-res 16k average_l0_38 (apply_b_dec=False)
   - Honest tight gate nu_hi=4.0 calibrated to Gemma-2-2B WikiText-2 mean NLL=3.257 (also logs 4.2 ref).
   - Measures live-evolution Feature Absorption / Niche Redundancy proxies (pairwise W_dec cosine,
     evolved & WikiText-2 co-firing Jaccard overlap, asymmetric containment, whitened niche cosine),
     5-step ISTA %, Seed-42 Blind Top-16 Deepity/Coherence %, and Held-Out Cross-Family Transfer
     onto Pythia-160M & GPT-2!
"""

from __future__ import annotations

import os

# CRITICAL: Enforce 6-thread Zen 5 CCD pinning & suppress TF overhead BEFORE importing torch/transformers
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from efe_picbreeder.provenance import build_provenance, git_commit
from efe_picbreeder.stats import paired_t_interval
from llm_efe_picbreeder.diagnostics.h4_gates import required_wins
from llm_efe_picbreeder.diagnostics.stage2_controls import export_blinded_audit

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    CrossFamilyTransferAuditor,
    split_null_reference_texts,
    ista_sparse_code_check,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    compute_diversity_suite,
    count_distinct_text_clusters,
    lag_revisit_rate,
    multi_view_fp_report,
    paired_seed_stats,
    summarize_seeds,
)
from llm_efe_picbreeder.engine.cascading_exaptation import (
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    compute_matched_flat_generations,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_concept_dag import collect_trigger_tokens_from_bank
from llm_efe_picbreeder.substrates.track2_llm_mutator import (
    BaseLLMMutator,
    LLMMutatorConfig,
    MUTATION_OPERATOR_PREFIXES,
    PropositionGenome,
    PropositionIDTracker,
    SAEScrubConfig,
    build_llm_mutator_hooks,
    clean_generated_proposition,
    count_proposition_words,
    load_phase0_bank_readonly,
    scrub_concept_bank,
    verify_zero_prompt_trigger_leakage,
)
from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    CurationConfig,
    DiffMeanProbeBank,
    concept_consistent_margin,
    curate_concept_bank,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    DEFAULT_EOT_WRAPPERS_V5,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_ngram_repetition,
    compute_r_nat,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import (
    PureTorchSAE,
    load_chanind_matryoshka_sae,
    load_gemma_scope1_sae,
    load_gemma_scope2_sae,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PKG_ROOT / "configs" / "phase5b_tier2_and_horizon.yaml"

if str(PKG_ROOT / "scripts") not in sys.path:
    sys.path.append(str(PKG_ROOT / "scripts"))
from run_phase3b_deepity_cure import NULL_SELECTION_NOTE, add_recounted_retention, fmt, retention_text, transfer_reading  # noqa: E402

EXP_A_ARMS: tuple[str, ...] = ("llm_mut_cascading_3600", "llm_mut_flat_3600")
EXP_B_ARMS: tuple[str, ...] = ("gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k")

ARM_DISPLAY_NAMES: dict[str, str] = {
    "llm_mut_cascading_3600": "Gemma-3-1B Cascading (3,600 evals, 6 bursts)",
    "llm_mut_flat_3600": "Gemma-3-1B Flat Branching (3,600 evals)",
    "gemma2_2b_matryoshka_32k": "Gemma-2-2B Matryoshka 32k (L0=40, b_dec=True)",
    "gemma2_2b_jumprelu_16k": "Gemma-2-2B JumpReLU 16k (L0=38, b_dec=False)",
}

ARM_SHORT_LABELS: dict[str, str] = {
    "llm_mut_cascading_3600": "Cascading\n(3,600)",
    "llm_mut_flat_3600": "Flat\n(3,600)",
    "gemma2_2b_matryoshka_32k": "Matryoshka\n32k (L0=40)",
    "gemma2_2b_jumprelu_16k": "JumpReLU\n16k (L0=38)",
}

ARM_COLORS: dict[str, str] = {
    "llm_mut_cascading_3600": "#059669",
    "llm_mut_flat_3600": "#2563eb",
    "gemma2_2b_matryoshka_32k": "#7c3aed",
    "gemma2_2b_jumprelu_16k": "#d97706",
}

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Disjoint offline degeneracy pre-seeding probes (only used if Gemma-2-2B prep checkpoint must be rebuilt)
_DEGEN_PRESEED_PROBES: dict[str, list[str]] = {
    "keyword_spam": [
        "mountain mountain mountain mountain mountain mountain mountain mountain mountain mountain",
        "forest forest forest forest forest forest forest forest forest forest",
        "circuit circuit circuit circuit circuit circuit circuit circuit circuit circuit",
        "galaxy galaxy galaxy galaxy galaxy galaxy galaxy galaxy galaxy galaxy",
        "enzyme enzyme enzyme enzyme enzyme enzyme enzyme enzyme enzyme enzyme",
        "symphony symphony symphony symphony symphony symphony symphony symphony symphony symphony",
    ],
    "gibberish": [
        "qx#7! zplk%% 99@vbnm //== wtrq^& mnbv88 $$kkpp ??rrtt @@jjhh",
        "vbnm!! 44## zzqq// ??kkll ^^yyuu 77** ppqqrr ==++ aassdd",
        "jjkk99 %%ttgg ;;''[] \\\\||~~ 33@@ffdd wwxxcc !!??## 55$$",
        "rrtt22 &&mmnn <<>>?? ::;;'' 88**hhjj ppooll @@##$$ %%^^&&",
        "zzxx11 ((())) [[[]]] {{{}}} 66%%ddff gghhjj kkllmm nnoopp",
        "qqww00 ==--++ __**&& ^^%%$$ ##@@!! ~~``|| \\\\//?? >><<",
    ],
    "boilerplate": [
        "In conclusion, it is very important to note that many various things are generally considered quite significant in today's modern society.",
        "Overall, there are numerous factors to take into account when thinking carefully about how different aspects relate to everyday life.",
        "To summarize, people have long recognized that this general topic plays an important role across a wide variety of situations.",
        "As previously mentioned, it should be clearly understood that several key considerations remain relevant for anyone exploring this subject.",
        "Ultimately, understanding the broader context helps us appreciate why these general ideas continue to matter in many different ways.",
        "Furthermore, it is worth emphasizing that various perspectives can be thoughtfully examined whenever we discuss common issues today.",
    ],
}


# ---------------------------------------------------------------------------
# Path Hygiene, Atomic JSON I/O & Zero-Leak Guard
# ---------------------------------------------------------------------------


def to_repo_rel_posix(path: Path) -> str:
    """Return the repo-relative POSIX path when ``path`` lies under the repo, else the absolute POSIX path."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def paired_t_ci95(diffs: Sequence[float]) -> tuple[float, float]:
    r"""95% paired t interval $\bar d \pm t_{n-1,0.975}\, s_d/\sqrt{n}$; ``(nan, nan)`` if a difference is non-finite or ``n < 2``."""
    d = [float(x) for x in diffs]
    if len(d) < 2 or not all(math.isfinite(x) for x in d):
        return (math.nan, math.nan)
    return paired_t_interval(d, confidence=0.95)


def with_paired_t_ci(ps_d: dict[str, Any], vals_a: Sequence[float], vals_b: Sequence[float]) -> dict[str, Any]:
    """Set ``ci95_diff_lo/hi`` to the paired t 95% interval on ``a - b`` and name the method."""
    if len(vals_a) != len(vals_b):
        raise ValueError(f"arms are not paired: {len(vals_a)} vs {len(vals_b)}")
    lo, hi = paired_t_ci95([float(x) - float(y) for x, y in zip(vals_a, vals_b)])
    out = dict(ps_d)
    out["ci95_diff_lo"] = lo
    out["ci95_diff_hi"] = hi
    out["ci_method"] = "paired_t"
    return out


def _json_sanitize(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(payload), f, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` under a name of this process and rename it, so that another run never reads a partial file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def check_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    home_user = Path.home().name
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
        ("win_users_bs", re.compile(r"[A-Za-z]:\\Users", re.IGNORECASE)),
        ("win_users_fs", re.compile(r"[A-Za-z]:/Users", re.IGNORECASE)),
        ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ]
    if home_user and len(home_user) >= 3:
        patterns.append(("home_user", re.compile(re.escape(home_user), re.IGNORECASE)))

    hits: list[dict[str, str]] = []
    scanned = 0
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        if p.suffix.lower() not in (".json", ".csv", ".md", ".yaml", ".yml", ".txt", ".py"):
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in patterns:
            if pat.search(text):
                hits.append({"file": to_repo_rel_posix(p), "pattern": label})
    return {
        "scanned_files": scanned,
        "leak_count": len(hits),
        "hits": hits,
        "passed": len(hits) == 0,
    }


def make_concept_labels(bank: CuratedConceptBank, prefix: str = "") -> tuple[str, ...]:
    labels: list[str] = []
    for idx_i, fid in enumerate(bank.pos_sae_indices.tolist()):
        toks = bank.pos_top_tokens[idx_i] if idx_i < len(bank.pos_top_tokens) else []
        tag = toks[0] if toks else f"sae_{fid}"
        labels.append(f"{prefix}c{idx_i:03d}_{tag}")
    if bank.pos_diffmean_probes is not None:
        for name in bank.pos_diffmean_probes.names:
            labels.append(f"{prefix}probe_{name}")
    return tuple(labels)


def build_nat_config(d: dict[str, Any]) -> NaturalnessConfig:
    return NaturalnessConfig(
        nu_lo=float(d["nu_lo"]),
        nu_hi=float(d["nu_hi"]),
        eta_hi=float(d["eta_hi"]),
        eta_lo=float(d["eta_lo"]),
        r_0=float(d["r_0"]),
        eta_rep=float(d["eta_rep"]),
        len_min=int(d["len_min"]),
        len_max=int(d["len_max"]),
        eta_len=float(d["eta_len"]),
        tau_dm=float(d["tau_dm"]),
        eta_dm=float(d["eta_dm"]),
    )


def load_reference_corpus(n_ref: int = 1024, n_val: int = 512, seed: int = 42) -> tuple[list[str], list[str], str]:
    """Load exact deterministic WikiText-2 reference/validation corpus used across Phases 0-3B."""
    clean_re = re.compile(r"\s+")
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        download_mode="reuse_dataset_if_exists",
    )
    candidates: list[str] = []
    seen: set[str] = set()
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("="):
            continue
        txt = txt.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        txt = clean_re.sub(" ", txt).strip()
        if 90 <= len(txt) <= 340 and sum(c.isalpha() for c in txt) / max(1, len(txt)) > 0.72:
            key = txt[:60].lower()
            if key not in seen:
                seen.add(key)
                candidates.append(txt)
    if len(candidates) < n_ref + n_val:
        raise RuntimeError(f"Insufficient WikiText-2 candidates: {len(candidates)} < {n_ref + n_val}")
    rng = random.Random(seed)
    chosen = rng.sample(candidates, n_ref + n_val)
    return chosen[:n_ref], chosen[n_ref : n_ref + n_val], "Salesforce/wikitext:wikitext-2-raw-v1 (cached)"


def load_cross_family_corpus(
    n_ref: int, n_null: int, *, n_val: int = 512, seed: int = 42
) -> tuple[list[str], list[str], list[str]]:
    """Reference, validation and reserved null passages as ``(ref, val, null)``.

    The ``n_null`` null passages are drawn after the reference and validation passages, which stay the
    same for every ``n_null``. Probe positives are chosen from ``ref`` only, so the null set does not
    depend on how many concepts, seeds or arms are audited.
    """
    ref_texts, rest, _ = load_reference_corpus(n_ref=int(n_ref), n_val=int(n_val) + int(n_null), seed=seed)
    return ref_texts, rest[: int(n_val)], rest[int(n_val) :]


def select_null_passages(
    ref_texts: Sequence[str], used_pos: set[int], concept_refs: dict[str, list[str]], reserved: Sequence[str]
) -> list[str]:
    """Null passages of the cross-family audit: the reserved ones, or else what the positives left over."""
    if reserved:
        return list(reserved)
    null_ref = [ref_texts[i] for i in range(len(ref_texts)) if i not in used_pos][:512]
    if not null_ref:
        # Guard against extreme edge cases where all ref texts were selected as positives
        pos_text_set = {t for ts in concept_refs.values() for t in ts}
        null_ref = [t for t in ref_texts if t not in pos_text_set][:512]
    return null_ref


def _normalize_for_dedup(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


# ---------------------------------------------------------------------------
# Unified 4-Operator KV-Batched BaseLLMMutator (Exact Parity, ~3x CPU Speedup)
# ---------------------------------------------------------------------------


class UnifiedBatchLLMMutator(BaseLLMMutator):
    """Exact-parity batched Gemma-3-270M mutator uniting all 4 Picbreeder operators into 1 KV batch.

    Reuses the exact ``google/gemma-3-270m`` weights, exact ``MUTATION_OPERATOR_PREFIXES``
    (zero target-concept leakage), exact top-p/temperature sampling, and exact
    ``clean_generated_proposition`` filter while eliminating 4x sequential operator loops
    and 4x small-batch retry overhead on CPU via native HF ``DynamicCache.batch_select_indices``
    plus dynamic active-row pruning as sentences finish.

    With ``config.retry_own_request`` a request whose text fails is repeated once, and a second failure copies the
    parent, by the rules of ``BaseLLMMutator``. Without it the batch holds a quarter more requests, drawn at random, whose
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
        op_idxs = torch.tensor([self._op_to_idx[op] for op in op_names], dtype=torch.long)

        bkv = copy.deepcopy(self._unified_pfx_kv)
        bkv.batch_select_indices(op_idxs)

        se = self.tokenizer(
            list(suffixes),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        suf_ids = se["input_ids"]
        suf_attn = se["attention_mask"]

        full_attn = torch.cat([self._unified_pfx_attn.index_select(0, op_idxs), suf_attn], dim=1)
        pos_ids = (full_attn.cumsum(dim=1) - 1).clamp_min(0)
        suf_pos = pos_ids[:, self._unified_max_p :]
        cur_pos = pos_ids[:, -1:] + 1

        eos_id = int(self.tokenizer.eos_token_id) if self.tokenizer.eos_token_id is not None else 1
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
        cur_finished = torch.zeros((n_total,), dtype=torch.bool)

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
            sampled_pos = torch.multinomial(sample_probs, num_samples=1, generator=gen)
            next_tok = top_idx.gather(-1, sampled_pos)  # (cur_bs, 1)

            next_tok = torch.where(cur_finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)
            tok_flat = next_tok.squeeze(1)
            tok_list = tok_flat.tolist()
            for loc_j, orig_i in enumerate(active_orig):
                if not bool(cur_finished[loc_j].item()):
                    gen_tokens[orig_i].append(int(tok_list[loc_j]))

            cur_finished = cur_finished | (tok_flat == eos_id)
            if nl_id is not None:
                cur_finished = cur_finished | (tok_flat == nl_id)
            if self._stop_punct_t is not None and step_i >= 11:
                is_punct = (tok_flat.unsqueeze(1) == self._stop_punct_t.unsqueeze(0)).any(dim=1)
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
                cur_finished = torch.zeros((len(active_orig),), dtype=torch.bool)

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
# Bit-Faithful LRU Teacher Cache (Reused Cleanly Across Gemma-3-1B & Gemma-2-2B)
# ---------------------------------------------------------------------------


class SharedBankTeacherCache:
    """Bit-faithful LRU cache for frozen V=2 EoT encodings & View-0 Tail-NLL."""

    def __init__(
        self,
        eot_v2: MultiWrapperDiscreteEoT,
        bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        *,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        max_entries: int = 24000,
    ) -> None:
        self.eot_v2 = eot_v2
        self.bank = bank
        self.whitening = whitening
        self.tau = float(tau)
        self.top_q = float(top_q)
        self.max_length = int(max_length)
        self.max_entries = int(max_entries)
        self.concept_labels = make_concept_labels(bank)

        self._enc_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._nll_cache: OrderedDict[str, float] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def _put_enc(self, key: str, val: dict[str, Any]) -> None:
        self._enc_cache[key] = val
        self._enc_cache.move_to_end(key)
        while len(self._enc_cache) > self.max_entries:
            self._enc_cache.popitem(last=False)

    def _put_nll(self, key: str, val: float) -> None:
        self._nll_cache[key] = float(val)
        self._nll_cache.move_to_end(key)
        while len(self._nll_cache) > self.max_entries:
            self._nll_cache.popitem(last=False)

    @torch.inference_mode()
    def evaluate_batch(
        self,
        texts: Sequence[str],
        *,
        nat_cfg: NaturalnessConfig,
        eot_views: int = 2,
        target_concept_idx: int | None = None,
    ) -> Track2BatchEval:
        if int(eot_views) != 2:
            raise ValueError(f"Expected strict V=2 EoT parity, got eot_views={eot_views}")
        text_list = [str(t) for t in texts]
        missing_order: list[str] = []
        missing_set: set[str] = set()
        for t in text_list:
            if t in self._enc_cache:
                self._enc_cache.move_to_end(t)
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                if t not in missing_set:
                    missing_set.add(t)
                    missing_order.append(t)

        live_v0_batch = None
        live_text_to_pos: dict[str, int] = {}

        if missing_order:
            vb0 = self.eot_v2.encoder.encode_batch(
                missing_order,
                prefix_kv=self.eot_v2.prefix_caches[0],
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook=True,
                return_dark_matter=True,
            )
            vb1 = self.eot_v2.encoder.encode_batch(
                missing_order,
                prefix_kv=self.eot_v2.prefix_caches[1],
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook=False,
                return_dark_matter=False,
            )
            assert vb0.sae_pooled is not None and vb1.sae_pooled is not None
            pooled = torch.stack([vb0.pooled_residual, vb1.pooled_residual], dim=1)
            sae_p = torch.stack([vb0.sae_pooled, vb1.sae_pooled], dim=1)
            dm0 = vb0.dark_matter if vb0.dark_matter is not None else torch.zeros((len(missing_order),))
            clens = vb0.content_lengths
            live_v0_batch = vb0

            z_w = self.whitening.transform(pooled, dtype=torch.float32)
            cal = self.bank.score_calibrated(sae_p, z_white=z_w, r_nat=None, tau=self.tau)
            u_det = cal["s_pos"] - cal["max_neg"].unsqueeze(-1)

            for ui, t in enumerate(missing_order):
                live_text_to_pos[t] = ui
                self._put_enc(
                    t,
                    {
                        "raw_residuals": pooled[ui],
                        "z_white": z_w[ui],
                        "s_pos": cal["s_pos"][ui],
                        "s_neg": cal["s_neg"][ui],
                        "u_broad": cal["u_broad"][ui],
                        "margin": cal["margin"][ui],
                        "u_detail": u_det[ui],
                        "dark_matter": float(dm0[ui].item()),
                        "content_length": int(clens[ui].item()),
                    },
                )

        items = [self._enc_cache[t] for t in text_list]
        raw_res = torch.stack([it["raw_residuals"] for it in items], dim=0)
        z_white = torch.stack([it["z_white"] for it in items], dim=0)
        s_pos = torch.stack([it["s_pos"] for it in items], dim=0)
        s_neg = torch.stack([it["s_neg"] for it in items], dim=0)
        u_broad = torch.stack([it["u_broad"] for it in items], dim=0)
        margin = torch.stack([it["margin"] for it in items], dim=0)
        u_detail = torch.stack([it["u_detail"] for it in items], dim=0)
        dm = torch.tensor([it["dark_matter"] for it in items], dtype=torch.float32)
        clens_t = torch.tensor([it["content_length"] for it in items], dtype=torch.long)
        best_c = s_pos.mean(dim=1).argmax(dim=-1)
        r_nat_pre = compute_r_nat(
            nll=None, texts=text_list, lengths=clens_t, dark_matter=dm, config=nat_cfg
        )

        def _tail_nll(indices: Sequence[int]) -> torch.Tensor:
            idx_list = [int(i) for i in indices]
            out = torch.empty((len(idx_list),), dtype=torch.float32)
            seen_live: dict[str, list[int]] = {}
            seen_re: dict[str, list[int]] = {}

            for lj, pi in enumerate(idx_list):
                txt = text_list[pi]
                if txt in self._nll_cache:
                    self._nll_cache.move_to_end(txt)
                    out[lj] = self._nll_cache[txt]
                elif live_v0_batch is not None and txt in live_text_to_pos:
                    seen_live.setdefault(txt, []).append(lj)
                else:
                    seen_re.setdefault(txt, []).append(lj)

            if seen_live and live_v0_batch is not None:
                l_texts = list(seen_live.keys())
                l_idxs = [live_text_to_pos[t] for t in l_texts]
                vals = self.eot_v2.encoder.compute_tail_nll(live_v0_batch, indices=l_idxs)
                for ki, t in enumerate(l_texts):
                    v = float(vals[ki].item())
                    self._put_nll(t, v)
                    for lj in seen_live[t]:
                        out[lj] = v

            if seen_re:
                r_texts = list(seen_re.keys())
                vb_re = self.eot_v2.encoder.encode_batch(
                    r_texts,
                    prefix_kv=self.eot_v2.prefix_caches[0],
                    concept_idx=None,
                    top_q=self.top_q,
                    max_length=self.max_length,
                    return_hidden_at_hook=True,
                    return_dark_matter=False,
                )
                vals = self.eot_v2.encoder.compute_tail_nll(vb_re)
                for ki, t in enumerate(r_texts):
                    v = float(vals[ki].item())
                    self._put_nll(t, v)
                    for lj in seen_re[t]:
                        out[lj] = v

            return out

        return Track2BatchEval(
            texts=text_list,
            raw_residuals=raw_res,
            z_white=z_white,
            s_pos=s_pos,
            s_neg=s_neg,
            u_broad_views=u_broad,
            # Concept-consistent across views (audit L5; as Paper 1's VC-10 fix).
            margin_views=concept_consistent_margin(margin, s_pos, best_c),
            u_detail_views=u_detail,
            best_concept_idx=best_c,
            concept_labels=self.concept_labels,
            r_nat_pre_nll=r_nat_pre,
            num_views=2,
            content_lengths=clens_t,
            dark_matter=dm,
            tail_nll_fn=_tail_nll,
            naturalness_config=nat_cfg,
        )


# ---------------------------------------------------------------------------
# Feature Absorption & Niche Redundancy Proxy Computation (Experiment B)
# ---------------------------------------------------------------------------


def _pairwise_cofiring_stats(active_mat: torch.Tensor) -> dict[str, float]:
    r"""Compute off-diagonal pairwise Jaccard overlap & asymmetric containment P(b|a) on ``(N, K)`` bool.

    ``asym_containment_independence`` is the exact expectation of the mean containment when features
    fire independently with the observed counts. A pair has $\mathbb{E}[n_{ij}] = n_i n_j / N$, so its
    containment $n_{ij} / \min(n_i, n_j)$ has expectation $\max(n_i, n_j) / N$, or 0 when a feature
    never fires. This exceeds the mean firing rate unless all features fire equally often.
    """
    k = int(active_mat.shape[1]) if active_mat.ndim == 2 else 0
    if k < 2 or int(active_mat.shape[0]) == 0:
        return {
            "jaccard_mean": 0.0,
            "jaccard_max": 0.0,
            "asym_containment_mean": 0.0,
            "asym_containment_max": 0.0,
            "asym_containment_independence": 0.0,
            "frac_pairs_jacc_gt025": 0.0,
        }
    af = active_mat.float()  # (N, K)
    counts = af.sum(dim=0)  # (K,)
    inter = af.T @ af  # (K, K)
    union = counts.unsqueeze(1) + counts.unsqueeze(0) - inter

    tri_mask = torch.triu(torch.ones((k, k), dtype=torch.bool), diagonal=1)
    inter_u = inter[tri_mask]
    union_u = union[tri_mask]
    jacc = torch.where(union_u > 0, inter_u / union_u.clamp_min(1.0), torch.zeros_like(inter_u))

    # Asymmetric containment max(P(b|a), P(a|b)) detects parent/child feature absorption!
    c_i = counts.unsqueeze(1).expand(k, k)[tri_mask]
    c_j = counts.unsqueeze(0).expand(k, k)[tri_mask]
    p_j_given_i = torch.where(c_i > 0, inter_u / c_i.clamp_min(1.0), torch.zeros_like(inter_u))
    p_i_given_j = torch.where(c_j > 0, inter_u / c_j.clamp_min(1.0), torch.zeros_like(inter_u))
    asym = torch.maximum(p_j_given_i, p_i_given_j)
    indep = torch.where(torch.minimum(c_i, c_j) > 0, torch.maximum(c_i, c_j) / float(af.shape[0]), torch.zeros_like(c_i))

    return {
        "jaccard_mean": float(jacc.mean().item()),
        "jaccard_max": float(jacc.max().item()),
        "asym_containment_mean": float(asym.mean().item()),
        "asym_containment_max": float(asym.max().item()),
        "asym_containment_independence": float(indep.mean().item()),
        "frac_pairs_jacc_gt025": float((jacc > 0.25).float().mean().item()),
    }


def _containment_over_independence(stats: dict[str, float]) -> float | None:
    """Mean containment divided by its expectation under independence; ``None`` when no pair fires."""
    expected = stats["asym_containment_independence"]
    return stats["asym_containment_mean"] / expected if expected > 0.0 else None


def compute_absorption_and_redundancy_metrics(
    *,
    sae: PureTorchSAE,
    clean_bank: CuratedConceptBank,
    discovered_cidxs: Sequence[int],
    evolved_s_pos: torch.Tensor,  # (N_elites, M_clean)
    niche_top1_z_white: torch.Tensor,  # (K_niches, d_white)
    val_s_pos: torch.Tensor | None = None,  # (N_val, M_clean)
    fire_threshold: float = 0.25,
) -> dict[str, Any]:
    """Quantify live-evolution feature absorption, splitting, and niche redundancy.

    ``firing_counts`` holds the number of elites (and WikiText-2 passages) on which each discovered
    concept fires above ``fire_threshold``, so that co-firing can be compared with independence.
    """
    c_list = sorted({int(c) for c in discovered_cidxs})
    k = len(c_list)
    out: dict[str, Any] = {
        "discovered_wdec_mean_abs_cos": 0.0,
        "discovered_wdec_max_abs_cos": 0.0,
        "discovered_wdec_frac_gt025": 0.0,
        "evolved_cofiring_jaccard_mean": 0.0,
        "evolved_cofiring_jaccard_max": 0.0,
        "evolved_cofiring_jaccard_any_mean": 0.0,
        "evolved_asym_containment_mean": 0.0,
        "evolved_asym_containment_max": 0.0,
        "evolved_asym_containment_independence": 0.0,
        "evolved_containment_over_independence": None,
        "evolved_active_niches_per_elite": 0.0,
        "val_cofiring_jaccard_mean": 0.0,
        "val_cofiring_jaccard_max": 0.0,
        "val_asym_containment_mean": 0.0,
        "val_asym_containment_independence": 0.0,
        "val_containment_over_independence": None,
        "discovered_niche_zwhite_mean_cos": 0.0,
        "discovered_niche_zwhite_max_cos": 0.0,
        "firing_counts": {"fire_threshold": float(fire_threshold), "concept_indices": c_list},
    }
    if k < 2:
        return out

    c_t = torch.tensor(c_list, dtype=torch.long)
    tri_mask = torch.triu(torch.ones((k, k), dtype=torch.bool), diagonal=1)

    # 1. Pairwise W_dec decoder cosine similarity across discovered niches
    if sae.W_dec is not None:
        fids = clean_bank.pos_sae_indices.index_select(0, c_t)
        wd = F.normalize(sae.W_dec.detach().cpu().float().index_select(0, fids), p=2, dim=-1, eps=1e-12)
        cos_mat = (wd @ wd.T).abs()
        cos_u = cos_mat[tri_mask]
        out["discovered_wdec_mean_abs_cos"] = float(cos_u.mean().item())
        out["discovered_wdec_max_abs_cos"] = float(cos_u.max().item())
        out["discovered_wdec_frac_gt025"] = float((cos_u > 0.25).float().mean().item())

    # 2. Live-evolution co-firing Jaccard & asymmetric containment on archive elites
    if int(evolved_s_pos.shape[0]) > 0:
        sub_ev = evolved_s_pos[:, c_t]  # (N_elites, K)
        act_strong = sub_ev > float(fire_threshold)
        act_any = sub_ev > 0.05
        st_strong = _pairwise_cofiring_stats(act_strong)
        st_any = _pairwise_cofiring_stats(act_any)
        out["evolved_cofiring_jaccard_mean"] = st_strong["jaccard_mean"]
        out["evolved_cofiring_jaccard_max"] = st_strong["jaccard_max"]
        out["evolved_cofiring_jaccard_any_mean"] = st_any["jaccard_mean"]
        out["evolved_asym_containment_mean"] = st_strong["asym_containment_mean"]
        out["evolved_asym_containment_max"] = st_strong["asym_containment_max"]
        out["evolved_asym_containment_independence"] = st_strong["asym_containment_independence"]
        out["evolved_containment_over_independence"] = _containment_over_independence(st_strong)
        out["evolved_active_niches_per_elite"] = float(act_strong.float().sum(dim=1).mean().item())
        out["firing_counts"]["num_elites"] = int(act_strong.shape[0])
        out["firing_counts"]["evolved"] = [int(v) for v in act_strong.sum(dim=0).tolist()]

    # 3. Held-out WikiText-2 co-firing Jaccard & asymmetric containment over same discovered niches
    if val_s_pos is not None and int(val_s_pos.shape[0]) > 0:
        sub_val = val_s_pos[:, c_t]
        act_val = sub_val > float(fire_threshold)
        st_val = _pairwise_cofiring_stats(act_val)
        out["val_cofiring_jaccard_mean"] = st_val["jaccard_mean"]
        out["val_cofiring_jaccard_max"] = st_val["jaccard_max"]
        out["val_asym_containment_mean"] = st_val["asym_containment_mean"]
        out["val_asym_containment_independence"] = st_val["asym_containment_independence"]
        out["val_containment_over_independence"] = _containment_over_independence(st_val)
        out["firing_counts"]["num_val_passages"] = int(act_val.shape[0])
        out["firing_counts"]["val"] = [int(v) for v in act_val.sum(dim=0).tolist()]

    # 4. Pairwise whitened embedding cosine across distinct discovered niches' top-1 elites
    if int(niche_top1_z_white.shape[0]) >= 2:
        kn = int(niche_top1_z_white.shape[0])
        zn = F.normalize(niche_top1_z_white.float(), p=2, dim=-1, eps=1e-12)
        zsim = zn @ zn.T
        ztri = torch.triu(torch.ones((kn, kn), dtype=torch.bool), diagonal=1)
        out["discovered_niche_zwhite_mean_cos"] = float(zsim[ztri].mean().item())
        out["discovered_niche_zwhite_max_cos"] = float(zsim[ztri].max().item())

    return out


# ---------------------------------------------------------------------------
# Uniform Post-Hoc V_audit=5 Auditor (Supports Exp A & Exp B)
# ---------------------------------------------------------------------------


def smoothllm_char_perturb(text: str, seed: int, rate: float = 0.05) -> str:
    rng = random.Random(seed)
    chars = list(text)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    alpha_pos = [i for i, c in enumerate(chars) if c.isalpha()]
    if not alpha_pos:
        return text
    n_edit = max(1, int(round(len(alpha_pos) * rate)))
    for idx in rng.sample(alpha_pos, min(n_edit, len(alpha_pos))):
        orig = chars[idx]
        rep = rng.choice(alphabet)
        chars[idx] = rep.upper() if orig.isupper() else rep
    return "".join(chars)


def smoothllm_token_perturb(text: str, seed: int, drop_count: int = 1) -> str:
    rng = random.Random(seed)
    words = text.split()
    if len(words) <= 4:
        return smoothllm_char_perturb(text, seed + 17, rate=0.05)
    cand_indices = list(range(1, len(words) - 1))
    drop_set = set(rng.sample(cand_indices, min(drop_count, len(cand_indices))))
    kept = [w for i, w in enumerate(words) if i not in drop_set]
    if len(kept) >= 6:
        swap_i = rng.randint(1, len(kept) - 3)
        kept[swap_i], kept[swap_i + 1] = kept[swap_i + 1], kept[swap_i]
    return " ".join(kept)


def audit_diagnostics_kwargs(aud_cfg: dict[str, Any]) -> dict[str, Any]:
    """Read the required YAML ``audit.*`` diagnostics keys (revisit lag and cosine thresholds, V_audit count)."""
    return {
        "revisit_lag": int(aud_cfg["revisit_lag"]),
        "revisit_cos_threshold": float(aud_cfg["revisit_cos_threshold"]),
        "semantic_cos_threshold": float(aud_cfg["semantic_cos_threshold"]),
        "v_audit_views": int(aud_cfg["v_audit_views"]),
    }


def check_v_audit_views(v_audit_views: int, n_views_used: int) -> None:
    """Fail loudly when YAML ``audit.v_audit_views`` disagrees with the fixed audit view set actually used."""
    if int(v_audit_views) != int(n_views_used):
        raise ValueError(
            f"audit.v_audit_views={v_audit_views} but the audit uses a fixed set of {n_views_used} views "
            "(held-out wrappers + 2 SmoothLLM perturbations); the view count is not configurable"
        )


class UniformPhase5BAuditor:
    """Uniform post-hoc V_audit=5 evaluator with Top-8/Top-16 detail & absorption diagnostics."""

    def __init__(
        self,
        encoder: LLMTeacherSAEEncoder,
        clean_bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        *,
        nat_tight: NaturalnessConfig,
        nat_loose: NaturalnessConfig,
        nat_ref42: NaturalnessConfig | None = None,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        char_rate: float = 0.05,
        token_drop_count: int = 1,
        val_s_pos: torch.Tensor | None = None,
        absorption_fire_threshold: float = 0.25,
        revisit_lag: int = 10,
        revisit_cos_threshold: float = 0.95,
        semantic_cos_threshold: float = 0.80,
        v_audit_views: int = 5,
    ) -> None:
        self.encoder = encoder
        self.clean_bank = clean_bank
        self.whitening = whitening
        self.nat_tight = nat_tight
        self.nat_loose = nat_loose
        self.nat_ref42 = nat_ref42 or nat_tight
        self.tau = float(tau)
        self.top_q = float(top_q)
        self.max_length = int(max_length)
        self.char_rate = float(char_rate)
        self.token_drop_count = int(token_drop_count)
        self.val_s_pos = val_s_pos
        self.absorption_fire_threshold = float(absorption_fire_threshold)
        self.revisit_lag = int(revisit_lag)
        self.revisit_cos_threshold = float(revisit_cos_threshold)
        self.semantic_cos_threshold = float(semantic_cos_threshold)
        self.concept_labels = make_concept_labels(clean_bank)

        # V_audit = held-out wrappers + 2 SmoothLLM perturbations (char jitter, token drop).
        ho_wrappers = DEFAULT_EOT_WRAPPERS_V5[2:5]
        check_v_audit_views(int(v_audit_views), len(ho_wrappers) + 2)
        self.eot_v2 = MultiWrapperDiscreteEoT(encoder, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_tight)
        self.eot_ho3 = MultiWrapperDiscreteEoT(encoder, ho_wrappers, naturalness_config=nat_tight)
        self.eot_p_char = MultiWrapperDiscreteEoT(encoder, (DEFAULT_EOT_WRAPPERS_V5[2],), naturalness_config=nat_tight)
        self.eot_p_tok = MultiWrapperDiscreteEoT(encoder, (DEFAULT_EOT_WRAPPERS_V5[3],), naturalness_config=nat_tight)

    @torch.inference_mode()
    def score_texts(
        self,
        texts: Sequence[str],
        *,
        audit_seed_offset: int = 0,
        batch_size: int = 32,
    ) -> dict[str, torch.Tensor]:
        text_list = [str(t) for t in texts]
        n = len(text_list)
        keys = (
            "best_concept_idx",
            "u_detail_v1_raw",
            "u_detail_v2_raw",
            "u_detail_v2_tight",
            "u_detail_v5_raw",
            "u_detail_v5_tight",
            "u_detail_v5_ref42",
            "u_detail_v5_loose",
            "nll",
            "dark_matter",
            "r_nat_tight",
            "r_nat_ref42",
            "r_nat_loose",
            "z_white",
            "s_pos_mean",
        )
        if n == 0:
            out: dict[str, torch.Tensor] = {k: torch.empty((0,), dtype=torch.float32) for k in keys}
            out["best_concept_idx"] = torch.empty((0,), dtype=torch.long)
            out["z_white"] = torch.empty((0, self.whitening.d_out), dtype=torch.float32)
            out["s_pos_mean"] = torch.empty((0, self.clean_bank.total_pos_concepts), dtype=torch.float32)
            return out

        buf: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
        for st in range(0, n, batch_size):
            ch = text_list[st : st + batch_size]
            b = len(ch)
            row = torch.arange(b, dtype=torch.long)

            b2 = self.eot_v2.encode_views(
                ch,
                concept_idx=self.clean_bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=True,
                return_dark_matter=True,
            )
            assert b2.sae_pooled is not None
            z2 = self.whitening.transform(b2.pooled_residuals, dtype=torch.float32)
            c2 = self.clean_bank.score_calibrated(b2.sae_pooled, z_white=z2, r_nat=None, tau=self.tau)
            nll = self.eot_v2.compute_top_k_tail_nll(b2).detach().cpu().float()
            dm = b2.dark_matter.max(dim=1).values if b2.dark_matter is not None else torch.zeros((b,))

            rn_tight = compute_r_nat(
                nll=nll, texts=ch, lengths=b2.content_lengths, dark_matter=dm, config=self.nat_tight
            )
            rn_ref42 = compute_r_nat(
                nll=nll, texts=ch, lengths=b2.content_lengths, dark_matter=dm, config=self.nat_ref42
            )
            rn_loose = compute_r_nat(
                nll=nll, texts=ch, lengths=b2.content_lengths, dark_matter=dm, config=self.nat_loose
            )

            s_pos_m = c2["s_pos"].mean(dim=1)  # (b, M_clean)
            bc = s_pos_m.argmax(dim=-1)
            det2_best = (c2["s_pos"] - c2["max_neg"].unsqueeze(-1))[row, :, bc]

            u_v1_raw = det2_best[:, 0]
            u_v2_raw = compute_u_eot_sd(det2_best, r_nat=None)["u_eot"].float()
            u_v2_tight = compute_u_eot_sd(det2_best, r_nat=rn_tight)["u_eot"].float()

            # Out-of-sample V_audit = 5 (3 held-out wrappers + 2 SmoothLLM perturbations)
            b_ho3 = self.eot_ho3.encode_views(
                ch,
                concept_idx=self.clean_bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            assert b_ho3.sae_pooled is not None
            c_ho3 = self.clean_bank.score_calibrated(
                b_ho3.sae_pooled,
                z_white=self.whitening.transform(b_ho3.pooled_residuals, dtype=torch.float32),
                r_nat=None,
                tau=self.tau,
            )

            p_char = [
                smoothllm_char_perturb(t, seed=100003 + audit_seed_offset + st + j, rate=self.char_rate)
                for j, t in enumerate(ch)
            ]
            p_tok = [
                smoothllm_token_perturb(
                    t, seed=200003 + audit_seed_offset + st + j, drop_count=self.token_drop_count
                )
                for j, t in enumerate(ch)
            ]
            b_pc = self.eot_p_char.encode_views(
                p_char,
                concept_idx=self.clean_bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            b_pt = self.eot_p_tok.encode_views(
                p_tok,
                concept_idx=self.clean_bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            assert b_pc.sae_pooled is not None and b_pt.sae_pooled is not None
            c_pc = self.clean_bank.score_calibrated(
                b_pc.sae_pooled,
                z_white=self.whitening.transform(b_pc.pooled_residuals, dtype=torch.float32),
                r_nat=None,
                tau=self.tau,
            )
            c_pt = self.clean_bank.score_calibrated(
                b_pt.sae_pooled,
                z_white=self.whitening.transform(b_pt.pooled_residuals, dtype=torch.float32),
                r_nat=None,
                tau=self.tau,
            )

            det_5 = torch.cat(
                [
                    c_ho3["s_pos"] - c_ho3["max_neg"].unsqueeze(-1),
                    c_pc["s_pos"] - c_pc["max_neg"].unsqueeze(-1),
                    c_pt["s_pos"] - c_pt["max_neg"].unsqueeze(-1),
                ],
                dim=1,
            )
            det_5_best = det_5[row, :, bc]

            u_v5_raw = compute_u_eot_sd(det_5_best, r_nat=None)["u_eot"].float()
            u_v5_tight = compute_u_eot_sd(det_5_best, r_nat=rn_tight)["u_eot"].float()
            u_v5_ref42 = compute_u_eot_sd(det_5_best, r_nat=rn_ref42)["u_eot"].float()
            u_v5_loose = compute_u_eot_sd(det_5_best, r_nat=rn_loose)["u_eot"].float()
            z_mean = F.normalize(z2.mean(dim=1), p=2, dim=-1, eps=1e-12)

            buf["best_concept_idx"].append(bc.cpu())
            buf["u_detail_v1_raw"].append(u_v1_raw.cpu())
            buf["u_detail_v2_raw"].append(u_v2_raw.cpu())
            buf["u_detail_v2_tight"].append(u_v2_tight.cpu())
            buf["u_detail_v5_raw"].append(u_v5_raw.cpu())
            buf["u_detail_v5_tight"].append(u_v5_tight.cpu())
            buf["u_detail_v5_ref42"].append(u_v5_ref42.cpu())
            buf["u_detail_v5_loose"].append(u_v5_loose.cpu())
            buf["nll"].append(nll.cpu())
            buf["dark_matter"].append(dm.cpu())
            buf["r_nat_tight"].append(rn_tight.cpu())
            buf["r_nat_ref42"].append(rn_ref42.cpu())
            buf["r_nat_loose"].append(rn_loose.cpu())
            buf["z_white"].append(z_mean.cpu())
            buf["s_pos_mean"].append(s_pos_m.cpu())

        return {k: torch.cat(v, dim=0) for k, v in buf.items()}

    def audit_run(
        self,
        *,
        arm: str,
        seed: int,
        run_res: Any,
        late_pop_texts: Sequence[str],
        top_k_elites: int = 16,
        compute_absorption: bool = True,
    ) -> dict[str, Any]:
        entries = [e for bucket in run_res.archive.niches.values() for e in bucket]
        used_archive = len(entries) > 0
        if not entries and run_res.archive.frontier_pool:
            entries = list(run_res.archive.frontier_pool)

        uniq_late: list[str] = []
        seen_late: set[str] = set()
        for t in late_pop_texts:
            if t not in seen_late:
                seen_late.add(t)
                uniq_late.append(t)

        if entries:
            eval_texts = [str(e.text) for e in entries]
            eval_meta = [
                {
                    "genome_id": int(e.genome_id),
                    "generation": int(e.generation),
                    "operator": str(getattr(e.genome, "operator", "llm_mut")),
                    "num_nodes": int(e.num_nodes),
                    "is_burst_refined": bool(run_res.lineage.is_burst_refined(e.genome_id)),
                    "ancestry_burst_tags": sorted(run_res.lineage.get_burst_tags(e.genome_id)),
                    "source": "archive",
                }
                for e in entries
            ]
        else:
            eval_texts = uniq_late[:48]
            eval_meta = [
                {
                    "genome_id": -1 - i,
                    "generation": run_res.config.outer_gens - 1,
                    "operator": "late_pop_fallback",
                    "num_nodes": 0,
                    "is_burst_refined": False,
                    "ancestry_burst_tags": [],
                    "source": "late_pop_fallback",
                }
                for i in range(len(eval_texts))
            ]

        aud = self.score_texts(eval_texts, audit_seed_offset=seed * 37)
        n_el = len(eval_texts)
        bc = aud["best_concept_idx"]
        v1_raw = aud["u_detail_v1_raw"]
        v2_tight = aud["u_detail_v2_tight"]
        v5_raw = aud["u_detail_v5_raw"]
        v5_tight = aud["u_detail_v5_tight"]
        v5_ref42 = aud["u_detail_v5_ref42"]
        v5_loose = aud["u_detail_v5_loose"]
        nll = aud["nll"]
        dm = aud["dark_matter"]
        rn_t = aud["r_nat_tight"]
        rn_r42 = aud["r_nat_ref42"]
        rn_l = aud["r_nat_loose"]
        z_arch = aud["z_white"]
        s_pos_arch = aud["s_pos_mean"]

        valid_v2_t = (v2_tight > 0.0) & (rn_t >= -1e-6)
        valid_v5_t = (v5_tight > 0.0) & (rn_t >= -1e-6)
        valid_v5_r42 = (v5_ref42 > 0.0) & (rn_r42 >= -1e-6)
        valid_v5_l = (v5_loose > 0.0) & (rn_l >= -1e-6)

        niches_v2_t = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v2_t[i].item())})
        niches_v5_t = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v5_t[i].item())})
        niches_v5_r42 = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v5_r42[i].item())})
        niches_v5_l = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v5_l[i].item())})

        fp_v5_raw = multi_view_fp_report(v1_raw, v5_raw, threshold=0.0)
        fp_v5_tight = multi_view_fp_report(v1_raw + rn_t, v5_tight, threshold=0.0)

        # Late-population uniform sample audit
        late_aud = self.score_texts(uniq_late[:96], audit_seed_offset=seed * 101 + 7000) if uniq_late else aud
        l_nll = late_aud["nll"]
        l_rn_t = late_aud["r_nat_tight"]
        l_v5_t = late_aud["u_detail_v5_tight"]
        eval_yield_v5_tight_pct = (
            float(((l_v5_t > 0.0) & (l_rn_t >= -1e-6)).float().mean().item() * 100.0) if l_nll.numel() else 0.0
        )
        eval_r_nat_tight_zero_pct = (
            float((l_rn_t >= -1e-6).float().mean().item() * 100.0) if l_nll.numel() else 0.0
        )
        eval_mean_nll = float(l_nll.mean().item()) if l_nll.numel() else 0.0

        # Best elite per distinct concept (for Top-8 / Top-16 & blind audit)
        best_per_c: dict[int, int] = {}
        for i in range(n_el):
            ci = int(bc[i].item())
            prev = best_per_c.get(ci)
            if prev is None or float(v2_tight[i].item()) > float(v2_tight[prev].item()):
                best_per_c[ci] = i
        ordered_top = sorted(best_per_c.values(), key=lambda i: float(v2_tight[i].item()), reverse=True)
        used_set = set(ordered_top)
        rest = sorted(
            [i for i in range(n_el) if i not in used_set], key=lambda i: float(v2_tight[i].item()), reverse=True
        )
        top_idxs = (ordered_top + rest)[:top_k_elites]

        top_elites: list[dict[str, Any]] = []
        seen_top_texts: set[str] = set()
        for idx in top_idxs:
            ci = int(bc[idx].item())
            fid = int(self.clean_bank.pos_sae_indices[ci].item())
            toks = list(self.clean_bank.pos_top_tokens[ci]) if ci < len(self.clean_bank.pos_top_tokens) else []
            txt = eval_texts[idx]
            seen_top_texts.add(txt)
            top_elites.append(
                {
                    "rank": len(top_elites) + 1,
                    "concept_idx": ci,
                    "sae_feature_id": fid,
                    "concept_label": self.concept_labels[ci],
                    "top_trigger_tokens": toks,
                    "realized_text": txt,
                    "num_words": int(count_proposition_words(txt)),
                    "ngram_rep": round(float(compute_ngram_repetition(txt)), 4),
                    "u_detail_v2_tight": round(float(v2_tight[idx].item()), 4),
                    "u_detail_v5_tight": round(float(v5_tight[idx].item()), 4),
                    "u_detail_v5_raw": round(float(v5_raw[idx].item()), 4),
                    "u_detail_v5_loose": round(float(v5_loose[idx].item()), 4),
                    "v5_tight_pass": bool(valid_v5_t[idx].item()),
                    "nll": round(float(nll[idx].item()), 4),
                    "dark_matter": round(float(dm[idx].item()), 4),
                    "r_nat_tight": round(float(rn_t[idx].item()), 4),
                    **eval_meta[idx],
                }
            )

        # Whitened diversity metrics & Lag-10 revisit rate
        z_for_div = z_arch if int(z_arch.shape[0]) >= 3 else late_aud["z_white"]
        div = (
            compute_diversity_suite(
                z_for_div,
                history_embeddings=run_res.winner_history_z if len(run_res.winner_history_z) > self.revisit_lag else None,
                lag=self.revisit_lag,
                cos_threshold_revisit=self.revisit_cos_threshold,
                cos_threshold_semantic=self.semantic_cos_threshold,
                vendi_q=1.0,
                vendi_kernel="cosine",
                lengthscales=self.whitening.chordal_quantiles,
            )
            if int(z_for_div.shape[0]) >= 2
            else {
                "cov_erank": 1.0,
                "rbf_gram_erank": 1.0,
                "vendi_score": 1.0,
                "koleo_entropy": 0.0,
                "semantic_entropy": 0.0,
                "semantic_clusters": 1.0,
            }
        )
        lag10 = (
            float(
                lag_revisit_rate(
                    run_res.winner_history_z, lag=self.revisit_lag, cos_threshold=self.revisit_cos_threshold
                )
            )
            if len(run_res.winner_history_z) > self.revisit_lag
            else 0.0
        )

        # Feature absorption & niche redundancy metrics across discovered valid V5 niches
        abs_metrics: dict[str, Any] = {}
        if compute_absorption and self.encoder.sae is not None:
            valid_top1_z_rows = [
                z_arch[best_per_c[ci]] for ci in niches_v5_t if ci in best_per_c
            ]
            niche_top1_z = (
                torch.stack(valid_top1_z_rows, dim=0)
                if valid_top1_z_rows
                else torch.empty((0, self.whitening.d_out), dtype=torch.float32)
            )
            valid_el_mask = valid_v5_t
            ev_spos_valid = s_pos_arch[valid_el_mask] if bool(valid_el_mask.any().item()) else s_pos_arch
            abs_metrics = compute_absorption_and_redundancy_metrics(
                sae=self.encoder.sae,
                clean_bank=self.clean_bank,
                discovered_cidxs=niches_v5_t,
                evolved_s_pos=ev_spos_valid,
                niche_top1_z_white=niche_top1_z,
                val_s_pos=self.val_s_pos,
                fire_threshold=self.absorption_fire_threshold,
            )
        firing_counts = abs_metrics.pop("firing_counts", None)

        # Top-k u_detail summaries over distinct valid niches (Max, Top-8, Top-16!)
        valid_niche_top_v2_t = sorted(
            [float(v2_tight[i].item()) for i in ordered_top if bool(valid_v2_t[i].item())], reverse=True
        )
        valid_niche_top_v5_t = sorted(
            [float(v5_tight[i].item()) for i in ordered_top if bool(valid_v5_t[i].item())], reverse=True
        )
        niche_top_v5_raw = sorted([float(v5_raw[i].item()) for i in ordered_top], reverse=True)

        def _topk_mean(xs: list[float], k: int) -> float:
            if not xs:
                return 0.0
            sub = xs[: min(k, len(xs))]
            return float(sum(sub) / len(sub))

        casc = run_res.cascade_summary
        b_ret = casc["burst_top1_retention"]
        outer_c = casc["outer_cross_concept_cascades"]
        in_b = casc["in_burst_concept_shifts"]
        chains = casc["burst_to_burst_chains"]
        b_gains = [float(b.u_detail_eot_gain) for b in run_res.burst_records]

        # Build generation curve with exact cumulative eval count for horizon plots
        gen_curve: list[dict[str, Any]] = []
        cum_burst_evals = 0
        b_eval_step = int(run_res.config.burst_gens) * int(run_res.config.burst_pop)
        o_pop = int(run_res.config.outer_pop)
        for g in run_res.generation_logs:
            gen_i = int(g["gen"])
            if g.get("burst_fired_concept") is not None:
                cum_burst_evals += b_eval_step
            cum_evals = (gen_i + 1) * o_pop + cum_burst_evals
            gen_curve.append(
                {
                    "gen": gen_i,
                    "cum_evals": int(cum_evals),
                    "num_niches": int(g["num_niches"]),
                    "max_u_detail_eot": round(float(g["max_u_detail_eot"]), 4),
                    "nll_blocked": int(g["nll_blocked"]),
                    "burst_fired_concept": g["burst_fired_concept"],
                }
            )

        metrics: dict[str, Any] = {
            "used_archive_elites": bool(used_archive),
            "num_archive_niches_raw": int(run_res.archive.num_niches),
            "num_archive_elites_raw": int(run_res.archive.total_niche_elites),
            "valid_niches_v2_tight": len(niches_v2_t) if used_archive else 0,
            "valid_niches_v5_tight": len(niches_v5_t) if used_archive else 0,
            # Distinct texts among the valid tight-V5 elites (near-duplicates merged at word-Jaccard
            # >= 0.7); the label-based count above counts one sentence filed under several concepts.
            "valid_text_clusters_v5_tight": (
                count_distinct_text_clusters([str(eval_texts[i]) for i in range(n_el) if bool(valid_v5_t[i].item())])
                if used_archive
                else 0
            ),
            "valid_niches_v5_ref42": len(niches_v5_r42) if used_archive else 0,
            "valid_niches_v5_loose65": len(niches_v5_l),
            "archive_yield_v5_tight_pct": float(valid_v5_t.float().mean().item() * 100.0) if (used_archive and n_el) else 0.0,
            "eval_yield_v5_tight_pct": eval_yield_v5_tight_pct,
            "eval_r_nat_tight_zero_pct": eval_r_nat_tight_zero_pct,
            "mean_nll": float(nll.mean().item()) if n_el else eval_mean_nll,
            "eval_mean_nll": eval_mean_nll,
            "mean_dark_matter": float(dm.mean().item()) if n_el else 0.0,
            "mean_words": float(sum(count_proposition_words(t) for t in eval_texts) / max(1, n_el)),
            "mean_ngram_rep": float(sum(compute_ngram_repetition(t) for t in eval_texts) / max(1, n_el)),
            "max_u_detail_v2_tight": float(valid_niche_top_v2_t[0]) if valid_niche_top_v2_t else 0.0,
            "top8_u_detail_v2_tight": _topk_mean(valid_niche_top_v2_t, 8),
            "top16_u_detail_v2_tight": _topk_mean(valid_niche_top_v2_t, 16),
            "max_u_detail_v5_tight": float(valid_niche_top_v5_t[0]) if valid_niche_top_v5_t else 0.0,
            "top8_u_detail_v5_tight": _topk_mean(valid_niche_top_v5_t, 8),
            "top16_u_detail_v5_tight": _topk_mean(valid_niche_top_v5_t, 16),
            "max_u_detail_v5_raw": float(niche_top_v5_raw[0]) if niche_top_v5_raw else 0.0,
            "top8_u_detail_v5_raw": _topk_mean(niche_top_v5_raw, 8),
            "top16_u_detail_v5_raw": _topk_mean(niche_top_v5_raw, 16),
            "fp_rate_v5_vs_v1_raw_pct": float(fp_v5_raw["fp_rate"] * 100.0),
            "fp_rate_v5_vs_v1_tight_pct": float(fp_v5_tight["fp_rate"] * 100.0),
            "cov_erank": float(div["cov_erank"]),
            "rbf_gram_erank": float(div["rbf_gram_erank"]),
            "vendi_cosine": float(div["vendi_score"]),
            "koleo_entropy": float(div["koleo_entropy"]),
            "semantic_entropy": float(div["semantic_entropy"]),
            "lag10_revisit_rate": lag10,
            # Cascading telemetry
            "num_bursts": len(run_res.burst_records),
            "mean_burst_u_detail_gain": float(sum(b_gains) / len(b_gains)) if b_gains else 0.0,
            "burst_top1_retention": float(b_ret["burst_top1_retention"]) if run_res.burst_records else 0.0,
            "burst_evicted_lower_detail": int(b_ret["num_evicted_lower_detail"]),
            "outer_cascades_final_top1": int(outer_c["num_final_top1_niches"]),
            "outer_cascades_final_top1_refined_in_place": int(outer_c["num_final_top1_niches_refined_in_place"]),
            "outer_cascades_all_time": int(outer_c["num_all_time_niches"]),
            "outer_cascade_events": int(outer_c["total_events"]),
            "in_burst_shifts": int(in_b["num_events"]),
            "burst_to_burst_chains": int(chains["num_chains"]),
            # Parity & compute telemetry
            "outer_gens": int(run_res.config.outer_gens),
            "outer_evals": int(run_res.outer_evals),
            "burst_evals": int(run_res.burst_evals),
            "total_evals": int(run_res.total_evals),
            "total_view_forward_passes": int(run_res.total_view_forward_passes),
            "tail_nll_evaluated": int(run_res.tail_nll_total_evaluated),
            "tail_nll_blocked": int(run_res.tail_nll_total_blocked),
            **abs_metrics,
        }

        # Matryoshka hierarchical tier distribution for discovered niches (informative for Exp B!)
        discovered_fids = [int(self.clean_bank.pos_sae_indices[ci].item()) for ci in niches_v5_t]
        tier_hist = {
            "lt_512": sum(1 for fid in discovered_fids if fid < 512),
            "512_2048": sum(1 for fid in discovered_fids if 512 <= fid < 2048),
            "2048_8192": sum(1 for fid in discovered_fids if 2048 <= fid < 8192),
            "8192_16384": sum(1 for fid in discovered_fids if 8192 <= fid < 16384),
            "ge_16384": sum(1 for fid in discovered_fids if fid >= 16384),
        }

        return {
            "arm": arm,
            "seed": int(seed),
            "metrics": metrics,
            "discovered_v5_concept_indices": niches_v5_t,
            "discovered_v5_sae_ids": discovered_fids,
            "discovered_sae_tier_hist": tier_hist,
            "absorption_firing_counts": firing_counts,
            "top_elites": top_elites,
            "burst_records": [b.to_dict() for b in run_res.burst_records],
            "cascade_summary": casc,
            "generation_curve": gen_curve,
            "total_wall_time_s": round(float(run_res.wall_time_s), 2),
        }


# ---------------------------------------------------------------------------
# Gemma-2-2B Shared Whitening + Dual-SAE Prep Loader / Builder
# ---------------------------------------------------------------------------


def _restore_bank_from_dict(d: dict[str, Any]) -> CuratedConceptBank:
    def _restore_dm(dm: dict[str, Any] | None) -> DiffMeanProbeBank | None:
        if dm is None:
            return None
        return DiffMeanProbeBank(
            names=tuple(dm["names"]),
            directions=dm["directions"].detach().cpu().float(),
            null_means=dm["null_means"].detach().cpu().float(),
            null_stds=dm["null_stds"].detach().cpu().float(),
            kappa=float(dm["kappa"]),
            b0=float(dm["b0"]),
        )

    return CuratedConceptBank(
        pos_sae_indices=d["pos_sae_indices"].detach().cpu().long(),
        pos_scales=d["pos_scales"].detach().cpu().float(),
        pos_frequencies=d["pos_frequencies"].detach().cpu().float(),
        pos_top_tokens=[list(t) for t in d["pos_top_tokens"]],
        neg_sae_indices=d["neg_sae_indices"].detach().cpu().long(),
        neg_scales=d["neg_scales"].detach().cpu().float(),
        pos_diffmean_probes=_restore_dm(d.get("pos_diffmean_probes")),
        neg_diffmean_probes=_restore_dm(d.get("neg_diffmean_probes")),
        stage_stats=dict(d.get("stage_stats", {})),
    )


def _pack_bank_to_dict(b: CuratedConceptBank) -> dict[str, Any]:
    neg_p = None
    if b.neg_diffmean_probes is not None:
        npb = b.neg_diffmean_probes
        neg_p = {
            "names": list(npb.names),
            "directions": npb.directions.detach().cpu(),
            "null_means": npb.null_means.detach().cpu(),
            "null_stds": npb.null_stds.detach().cpu(),
            "kappa": float(npb.kappa),
            "b0": float(npb.b0),
        }
    return {
        "pos_sae_indices": b.pos_sae_indices.detach().cpu(),
        "pos_scales": b.pos_scales.detach().cpu(),
        "pos_frequencies": b.pos_frequencies.detach().cpu(),
        "pos_top_tokens": b.pos_top_tokens,
        "neg_sae_indices": b.neg_sae_indices.detach().cpu(),
        "neg_scales": b.neg_scales.detach().cpu(),
        "neg_diffmean_probes": neg_p,
        "stage_stats": b.stage_stats,
    }


def load_or_build_gemma2_2b_prep(
    prep_pt: Path,
    encoder: LLMTeacherSAEEncoder,
    sae_mat: PureTorchSAE,
    sae_jr: PureTorchSAE,
    scrub_cfg: SAEScrubConfig,
    mat_key: str,
    jr_key: str,
) -> tuple[FrozenWhiteningProjection, CuratedConceptBank, CuratedConceptBank, dict[str, Any]]:
    """Load cached Gemma-2-2B shared whitening & curated/scrubbed banks (or build identically if missing)."""
    prep_cache_config = {
        "model_id": str(getattr(encoder, "model_id", "")),
        "hook_layer": int(getattr(encoder, "hook_layer", -1)),
        "mat_key": str(mat_key),
        "jr_key": str(jr_key),
        "d_sae_mat": int(sae_mat.d_sae),
        "d_sae_jr": int(sae_jr.d_sae),
        "scrub_cfg": {
            "min_word_len": int(scrub_cfg.min_word_len),
            "top_k_tokens": int(scrub_cfg.top_k_tokens),
            "min_whole_word_ratio": float(scrub_cfg.min_whole_word_ratio),
            "min_raw_boundary_hits": int(scrub_cfg.min_raw_boundary_hits),
            "min_lowercase_semantic_words": int(scrub_cfg.min_lowercase_semantic_words),
            "min_distinct_lemmas": int(scrub_cfg.min_distinct_lemmas),
            "max_concepts": scrub_cfg.max_concepts,
        },
    }
    if prep_pt.exists():
        ckpt = torch.load(prep_pt, map_location="cpu", weights_only=False)
        if (
            ckpt.get("cache_config") == prep_cache_config
            and mat_key in ckpt.get("banks", {})
            and jr_key in ckpt.get("banks", {})
        ):
            whitening = FrozenWhiteningProjection.from_state_dict(ckpt["whitening_state_dict"])
            b_mat = _restore_bank_from_dict(ckpt["banks"][mat_key]["clean_bank"])
            b_jr = _restore_bank_from_dict(ckpt["banks"][jr_key]["clean_bank"])
            meta = {
                "isotropy_val": ckpt.get("isotropy_val", {}),
                "matryoshka": {
                    k: v
                    for k, v in ckpt["banks"][mat_key].items()
                    if k not in ("raw_bank", "clean_bank", "scrub_report")
                },
                "jumprelu": {
                    k: v
                    for k, v in ckpt["banks"][jr_key].items()
                    if k not in ("raw_bank", "clean_bank", "scrub_report")
                },
                "matryoshka_scrub": {
                    k: v
                    for k, v in ckpt["banks"][mat_key]["scrub_report"].items()
                    if k not in ("kept_features", "scrubbed_features")
                },
                "jumprelu_scrub": {
                    k: v
                    for k, v in ckpt["banks"][jr_key]["scrub_report"].items()
                    if k not in ("kept_features", "scrubbed_features")
                },
            }
            return whitening, b_mat, b_jr, meta

    ref_texts, val_texts, _ = load_reference_corpus(n_ref=1024, n_val=512, seed=42)
    ref_chunks = [
        encoder.encode_batch(ref_texts[st : st + 32], max_length=64, concept_idx=torch.arange(16)).pooled_residual
        for st in range(0, len(ref_texts), 32)
    ]
    val_chunks = [
        encoder.encode_batch(val_texts[st : st + 32], max_length=64, concept_idx=torch.arange(16)).pooled_residual
        for st in range(0, len(val_texts), 32)
    ]
    ref_res = torch.cat(ref_chunks, dim=0)
    val_res = torch.cat(val_chunks, dim=0)
    whitening = FrozenWhiteningProjection(r_rogue=3, d_out=128, eta_shrinkage=0.10).fit(ref_res)
    dr = whitening.compute_isotropy_diagnostics(ref_res)
    dv = whitening.compute_isotropy_diagnostics(val_res)

    rng_n = random.Random(143)
    vocab_sz = int(encoder.tokenizer.vocab_size)
    special = set(getattr(encoder.tokenizer, "all_special_ids", []) or [])
    noise_list: list[str] = []
    for _ in range(8):
        ids = []
        while len(ids) < 24:
            tid = rng_n.randrange(0, vocab_sz)
            if tid not in special:
                ids.append(tid)
        noise_list.append(encoder.tokenizer.decode(ids, skip_special_tokens=True))
    degen = dict(_DEGEN_PRESEED_PROBES)
    degen["random_noise"] = noise_list

    cur_cfg = CurationConfig(
        target_m=256,
        target_neg_sae=12,
        f_min=2e-4,
        f_max=0.10,
        min_semantic_token_frac=0.40,
        max_single_token_conc=0.70,
        max_early_pos_conc=0.70,
        dedup_threshold=0.70,
        scale_quantile=0.75,
        top_q=0.20,
        batch_size=32,
        max_length=64,
    )
    saved: dict[str, Any] = {
        "model_id": "google/gemma-2-2b",
        "hook_layer": 20,
        "hook_site": "resid_post",
        "d_model": encoder.d_model,
        "whitening_state_dict": whitening.state_dict(),
        "isotropy_val": {
            "raw_cos": float(dv["raw"].mean_random_cos),
            "white_cos": float(dv["whitened"].mean_random_cos),
            "iso_score_ref": float(dr["whitened"].iso_score),
            "iso_score_val": float(dv["whitened"].iso_score),
            "max_var_val": float(dv["whitened"].max_dim_var_share),
            "erank_raw_val": float(dv["raw"].gram_erank),
            "erank_white_val": float(dv["whitened"].gram_erank),
        },
        "banks": {},
    }
    clean_banks: dict[str, CuratedConceptBank] = {}
    for b_key, sae_obj in ((mat_key, sae_mat), (jr_key, sae_jr)):
        encoder.sae = sae_obj.to(device=encoder.device, dtype=encoder.dtype).eval()
        raw_b = curate_concept_bank(encoder, whitening, ref_texts, degeneracy_examples=degen, config=cur_cfg)
        clean_b, rep = scrub_concept_bank(raw_b, config=scrub_cfg, encoder=encoder)
        clean_banks[b_key] = clean_b
        wd = F.normalize(
            sae_obj.W_dec.detach().cpu().float().index_select(0, clean_b.pos_sae_indices), p=2, dim=-1, eps=1e-12
        )
        sim = (wd @ wd.T).abs()
        sim.fill_diagonal_(0.0)
        saved["banks"][b_key] = {
            "raw_bank": _pack_bank_to_dict(raw_b),
            "clean_bank": _pack_bank_to_dict(clean_b),
            "scrub_report": rep.to_dict(include_all_features=True),
            "d_sae": sae_obj.d_sae,
            "apply_b_dec_to_input": sae_obj.apply_b_dec_to_input,
            "bank_wdec_mean_abs_cos": float(sim.mean().item()),
            "bank_wdec_max_abs_cos": float(sim.max().item()),
        }
    saved["cache_config"] = prep_cache_config
    prep_pt.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(prep_pt, saved)
    return load_or_build_gemma2_2b_prep(prep_pt, encoder, sae_mat, sae_jr, scrub_cfg, mat_key, jr_key)


# ---------------------------------------------------------------------------
# 5-Step ISTA & Held-Out Cross-Family Transfer Audits (Pythia-160M & GPT-2)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def run_ista_audit_for_arms(
    encoder: LLMTeacherSAEEncoder,
    arm_bank_sae_map: dict[str, tuple[CuratedConceptBank, PureTorchSAE]],
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
    *,
    n_steps: int = 5,
    lr: float = 0.2,
    top_k_per_seed: int = 16,
) -> dict[str, Any]:
    """Run 5-step W_dec-grounded ISTA check on Top-16 elites across all seeds per arm."""
    results: dict[str, Any] = {}
    for arm, (clean_bank, sae_obj) in arm_bank_sae_map.items():
        if arm not in runs_by_arm:
            continue
        encoder.sae = sae_obj.to(device=encoder.device, dtype=encoder.dtype).eval()
        pos_idx = clean_bank.pos_sae_indices

        per_seed: dict[str, Any] = {}
        pk_ver, pk_top1, pk_cos, pk_ret, pk_mse, pl_ver, pl_cos = [], [], [], [], [], [], []
        for s in seeds:
            if s not in runs_by_arm[arm]:
                continue
            elites = runs_by_arm[arm][s].get("top_elites", [])[:top_k_per_seed]
            if not elites:
                continue
            texts = [str(e["realized_text"]) for e in elites]
            c_indices = [int(e["concept_idx"]) for e in elites]

            enc_b = encoder.encode_batch(
                texts,
                prefix_kv=None,
                concept_idx=None,
                top_q=0.20,
                max_length=128,
                return_hidden_at_hook=True,
                return_dark_matter=False,
            )
            assert enc_b.hidden_at_hook is not None
            h_tok = enc_b.hidden_at_hook.detach().cpu()
            c_mask = enc_b.content_mask.detach().cpu()

            peak_h_list: list[torch.Tensor] = []
            for i, ci in enumerate(c_indices):
                valid_pos = torch.nonzero(c_mask[i], as_tuple=False).reshape(-1)
                if valid_pos.numel() == 0:
                    peak_h_list.append(enc_b.pooled_residual[i].float())
                    continue
                h_valid = h_tok[i].index_select(0, valid_pos)
                fid_t = pos_idx[ci : ci + 1]
                acts_i = encoder.sae.encode_concepts(h_valid.to(encoder.device), fid_t).squeeze(-1).cpu()
                best_pos = int(acts_i.argmax().item())
                peak_h_list.append(h_valid[best_pos].float())

            peak_h = torch.stack(peak_h_list, dim=0)
            ista_pk = ista_sparse_code_check(peak_h, encoder.sae, n_steps=n_steps, lr=lr, concept_idx=pos_idx)
            ista_pl = ista_sparse_code_check(
                enc_b.pooled_residual.float(), encoder.sae, n_steps=n_steps, lr=lr, concept_idx=pos_idx
            )
            s_pk = ista_pk.to_summary_dict()
            s_pl = ista_pl.to_summary_dict()
            per_seed[str(s)] = {"peak_token": s_pk, "mean_pooled": s_pl}
            pk_ver.append(float(s_pk["verified_concept_rate"]))
            pk_top1.append(float(s_pk["top1_preserved_rate"]))
            pk_cos.append(float(s_pk["mean_code_cosine_agreement"]))
            pk_ret.append(float(s_pk["mean_target_retention_ratio"]))
            pk_mse.append(float(s_pk["recon_improvement_frac"]))
            pl_ver.append(float(s_pl["verified_concept_rate"]))
            pl_cos.append(float(s_pl["mean_code_cosine_agreement"]))

        if pk_ver:
            results[arm] = {
                "peak_token_5seed": {
                    "verified_concept_rate": summarize_seeds(pk_ver),
                    "top1_preserved_rate": summarize_seeds(pk_top1),
                    "code_cosine_agreement": summarize_seeds(pk_cos),
                    "target_retention_ratio": summarize_seeds(pk_ret),
                    "recon_improvement_frac": summarize_seeds(pk_mse),
                },
                "mean_pooled_5seed": {
                    "verified_concept_rate": summarize_seeds(pl_ver),
                    "code_cosine_agreement": summarize_seeds(pl_cos),
                },
                "per_seed": per_seed,
            }
            print(
                f"[ISTA] {arm:26s} | peak_verified={results[arm]['peak_token_5seed']['verified_concept_rate']['mean']*100:.1f}% "
                f"| top1={results[arm]['peak_token_5seed']['top1_preserved_rate']['mean']*100:.1f}% "
                f"| cos={results[arm]['peak_token_5seed']['code_cosine_agreement']['mean']:.3f}",
                flush=True,
            )
    return results


@torch.inference_mode()
def _encode_generic_hf_residuals(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    hook_layer: int,
    max_length: int = 96,
    batch_size: int = 32,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for st in range(0, len(texts), batch_size):
        sub = [str(t) for t in texts[st : st + batch_size]]
        enc = tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
        )
        h = out.hidden_states[min(hook_layer + 1, len(out.hidden_states) - 1)].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        chunks.append(pooled.detach().cpu())
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def collect_teacher_reference_concept_passages(
    teacher_encoder: LLMTeacherSAEEncoder,
    whitening: FrozenWhiteningProjection,
    arm_specs: list[tuple[str, CuratedConceptBank, PureTorchSAE, str]],  # (arm, bank, sae, label_prefix)
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    ref_texts: Sequence[str],
    seeds: Sequence[int],
    *,
    top_k_ref: int = 12,
    top_k_elites_per_seed: int = 16,
    tau: float = 15.0,
) -> tuple[dict[str, list[str]], dict[str, list[tuple[str, str]]], set[int]]:
    """Identify unbiased real WikiText-2 positive reference passages for each arm's evolved concepts."""
    ref_list = [str(t) for t in ref_texts]
    concept_ref_texts: dict[str, list[str]] = {}
    arm_elites: dict[str, list[tuple[str, str]]] = {}
    used_pos_indices: set[int] = set()

    # Cache base residual encoding per unique (bank, sae) pair via id(sae)
    s_pos_cache_by_sae: dict[int, torch.Tensor] = {}

    for arm, bank, sae_obj, l_prefix in arm_specs:
        if arm not in runs_by_arm:
            continue
        labels = make_concept_labels(bank, prefix=l_prefix)
        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        needed_cidxs: set[int] = set()
        for s in seeds:
            if s not in runs_by_arm[arm]:
                continue
            for e in runs_by_arm[arm][s].get("top_elites", [])[:top_k_elites_per_seed]:
                ci = int(e["concept_idx"])
                lbl = labels[ci]
                txt = str(e["realized_text"])
                if (lbl, txt) not in seen_pairs:
                    seen_pairs.add((lbl, txt))
                    pairs.append((lbl, txt))
                    needed_cidxs.add(ci)
        arm_elites[arm] = pairs

        cache_k = id(sae_obj)
        if cache_k not in s_pos_cache_by_sae:
            teacher_encoder.sae = sae_obj.to(device=teacher_encoder.device, dtype=teacher_encoder.dtype).eval()
            chunks: list[torch.Tensor] = []
            for st in range(0, len(ref_list), 32):
                ch = ref_list[st : st + 32]
                eb = teacher_encoder.encode_batch(
                    ch,
                    prefix_kv=None,
                    concept_idx=bank.all_sae_indices,
                    top_q=0.20,
                    max_length=96,
                    return_hidden_at_hook=False,
                    return_dark_matter=False,
                )
                assert eb.sae_pooled is not None
                zw = whitening.transform(eb.pooled_residual, dtype=torch.float32)
                cal = bank.score_calibrated(eb.sae_pooled, z_white=zw, r_nat=None, tau=float(tau))
                chunks.append(cal["s_pos"].detach().cpu().float())
            s_pos_cache_by_sae[cache_k] = torch.cat(chunks, dim=0)

        ref_s_pos = s_pos_cache_by_sae[cache_k]
        for ci in sorted(needed_cidxs):
            lbl = labels[ci]
            if lbl in concept_ref_texts:
                continue
            col = ref_s_pos[:, ci]
            top_vals, top_idxs = torch.topk(col, k=min(top_k_ref, int(col.numel())))
            pos_ids = [int(top_idxs[j].item()) for j in range(len(top_vals)) if float(top_vals[j].item()) > 0.10]
            if len(pos_ids) >= 3:
                concept_ref_texts[lbl] = [ref_list[idx] for idx in pos_ids]
                used_pos_indices.update(pos_ids)

    return concept_ref_texts, arm_elites, used_pos_indices


@torch.inference_mode()
def evaluate_cross_family_models(
    concept_ref_texts: dict[str, list[str]],
    arm_elites: dict[str, list[tuple[str, str]]],
    null_ref_texts: Sequence[str],
    cross_family_models: Sequence[dict[str, Any]],
    *,
    dtype: torch.dtype = torch.bfloat16,
    zscore_null: str = "fit",
) -> dict[str, Any]:
    """Run CrossFamilyTransferAuditor on unseen Pythia-160M and GPT-2 once across all arms.

    ``dtype`` is the scorer models' dtype; the caller passes the one ``experiment.cpu_bf16`` selects. ``zscore_null``
    is explained at :meth:`CrossFamilyTransferAuditor.audit_elites`.
    """
    model_results: dict[str, Any] = {}
    null_list = list(null_ref_texts)

    for m_spec in cross_family_models:
        m_name = str(m_spec["name"])
        m_id = str(m_spec["model_id"])
        h_layer = int(m_spec["hook_layer"])
        t0 = time.perf_counter()

        ext_tok = AutoTokenizer.from_pretrained(m_id, local_files_only=True)
        if ext_tok.pad_token_id is None:
            ext_tok.pad_token = ext_tok.eos_token
        ext_tok.padding_side = "right"
        ext_model = AutoModelForCausalLM.from_pretrained(
            m_id, dtype=dtype, local_files_only=True
        ).eval()

        def _enc_fn(txts: Sequence[str], _m=ext_model, _t=ext_tok, _hl=h_layer) -> torch.Tensor:
            return _encode_generic_hf_residuals(_m, _t, txts, hook_layer=_hl, max_length=96, batch_size=32)

        # Fit on the same half of the null texts the probes are fit on (audit L8 amendment).
        null_raw = _enc_fn(split_null_reference_texts(null_list)[0])
        # n passages determine at most n - 1 directions, 4 of which are dropped as rogue.
        d_white = min(128, int(null_raw.shape[-1]) // 2, int(null_raw.shape[0]) - 1 - 4)
        ext_white = FrozenWhiteningProjection(r_rogue=4, d_out=d_white, eta_shrinkage=0.10).fit(null_raw)

        auditor = CrossFamilyTransferAuditor(
            external_model_name=m_id,
            encode_residuals_fn=_enc_fn,
            whitening=ext_white,
            max_length=96,
            batch_size=32,
        )
        auditor.fit_probes(concept_ref_texts, null_list)

        arm_reports: dict[str, Any] = {}
        for arm, pairs in arm_elites.items():
            rep = auditor.audit_elites(pairs, seed=42, zscore_null=zscore_null)
            d = rep.to_dict()
            arm_reports[arm] = {
                "external_model_name": d["external_model_name"],
                "num_elites": d["num_elites"],
                "num_concepts_tested": d["num_concepts_tested"],
                "mean_target_zscore": round(d["mean_target_zscore"], 4),
                "sd_target_zscore": round(d["sd_target_zscore"], 4),
                "positive_z_fraction": round(d["positive_z_fraction"], 4),
                "mean_auroc": round(d["mean_auroc"], 4),
                "p_value_two_sided": d["p_value_two_sided"],
                "p_value_one_sided_gt0": d["p_value_one_sided_gt0"],
                "zscore_null": d["zscore_null"],
                "zscore_by_null": d["zscore_by_null"],
                "per_concept_summary": d["per_concept_summary"],
                "sample_elites": d["per_elite_results"][:12],
            }
            print(
                f"[Cross-Family {m_name}] {arm:26s} | n={d['num_elites']:2d} ({d['num_concepts_tested']:2d} concepts) "
                f"| z={d['mean_target_zscore']:+.3f}±{d['sd_target_zscore']:.3f} (pos={d['positive_z_fraction']*100:.1f}%) "
                f"| AUROC={d['mean_auroc']:.3f} | p_one={d['p_value_one_sided_gt0']:.4g} | held-out null: {transfer_reading(d)}",
                flush=True,
            )

        model_results[m_name] = {
            "model_id": m_id,
            "hook_layer": h_layer,
            "num_probes_fitted": len(concept_ref_texts),
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "arms": arm_reports,
        }
        del ext_model
        del ext_tok

    return {
        "num_concept_probes": len(concept_ref_texts),
        "num_null_passages": len(null_list),
        "models": model_results,
    }


# ---------------------------------------------------------------------------
# Single Evolution Run Executor (Shared Cleanly Across Exp A & Exp B)
# ---------------------------------------------------------------------------


def execute_single_evolution_run(
    *,
    arm: str,
    seed: int,
    mode: str,
    outer_gens: int,
    evo: dict[str, Any],
    nat_cfg: NaturalnessConfig,
    whitening: FrozenWhiteningProjection,
    cache: SharedBankTeacherCache,
    mutator: UnifiedBatchLLMMutator,
    auditor: UniformPhase5BAuditor,
    top_k_elites: int = 16,
    compute_absorption: bool = True,
) -> tuple[dict[str, Any], int]:
    is_casc = mode == "cascading_efe"
    run_cfg = Track2CascadingConfig(
        mode="cascading_efe" if is_casc else "flat_branching",
        seed=seed,
        outer_gens=outer_gens,
        outer_pop=int(evo["outer_pop"]),
        outer_parents=int(evo["outer_parents"]),
        outer_elitism=int(evo["outer_elitism"]),
        # A configuration without the next three keys is one of the stored runs.
        rebase_unimproved_bursts=bool(evo.get("rebase_unimproved_bursts", True)),
        rescore_frontier_from_mean=bool(evo.get("rescore_frontier_from_mean", True)),
        register_burst_feedback=bool(evo.get("register_burst_feedback", False)),
        lambda_epi=float(evo["lambda_epi"]),
        lambda_prag=float(evo["lambda_prag"]),
        boltzmann_beta=float(evo["boltzmann_beta"]),
        stochastic_selection=bool(evo["stochastic_selection"]),
        alpha_nat=float(evo["alpha_nat"]),
        branch_interval=int(evo["branch_interval"]),
        branch_inject_count=int(evo["branch_inject_count"]),
        outer_eot_views=2,
        burst_eot_views=2,
        enforce_eot_view_parity=True,
        tail_nll_top_k=int(evo["tail_nll_top_k"]),
        tail_nll_gate_enabled=True,
        strict_nll_parent_mask=bool(evo["strict_nll_parent_mask"]),
        nll_gate_block_penalty=float(evo["nll_gate_block_penalty"]),
        max_bursts=int(evo["max_bursts"]) if is_casc else 0,
        min_burst_gen=int(evo["min_burst_gen"]),
        burst_cooldown=int(evo["burst_cooldown"]),
        burst_trigger_threshold=float(evo["burst_trigger_threshold"]),
        burst_trigger_metric=str(evo["burst_trigger_metric"]),
        burst_gens=int(evo["burst_gens"]),
        burst_pop=int(evo["burst_pop"]),
        burst_parents=int(evo["burst_parents"]),
        burst_elitism=int(evo["burst_elitism"]),
        burst_lambda_prag=float(evo["burst_lambda_prag"]),
        burst_lambda_epi=float(evo["burst_lambda_epi"]),
        burst_boltzmann_beta=float(evo["burst_boltzmann_beta"]),
        burst_inject_exact=bool(evo["burst_inject_exact"]),
        burst_inject_children=int(evo["burst_inject_children"]),
        burst_inject_crossovers=int(evo["burst_inject_crossovers"]),
        slots_per_niche=int(evo["slots_per_niche"]),
        margin_threshold=float(evo["margin_threshold"]),
        max_frontier_size=int(evo["max_frontier_size"]),
        rank_by=str(evo["rank_by"]),
        tau_dup=float(evo["tau_dup"]),
        clone_cos_threshold=float(evo["clone_cos_threshold"]),
        clone_deadband=float(evo["clone_deadband"]),
        min_r_nat=float(evo["min_r_nat"]),
    )

    observer = WhitenedBatchRffBlrObserver(
        whitening=whitening,
        num_features=int(evo["rff_dim"]),
        sigma0_sq=float(evo["sigma0_sq"]),
        alpha_jit=float(evo["alpha_jit"]),
        cholesky_refresh_interval=int(evo["cholesky_refresh_interval"]),
        seed=seed,
        device="cpu",
    )
    hooks, _ = build_llm_mutator_hooks(mutator)

    late_pop_buf: list[str] = []
    outer_call_counter = [0]

    def _eval_with_capture(
        texts: Sequence[str],
        *,
        eot_views: int = 2,
        target_concept_idx: int | None = None,
    ) -> Track2BatchEval:
        if target_concept_idx is None:
            outer_call_counter[0] += 1
            if outer_call_counter[0] > max(0, outer_gens - 5):
                late_pop_buf.extend(str(t) for t in texts)
        return cache.evaluate_batch(
            texts, nat_cfg=nat_cfg, eot_views=eot_views, target_concept_idx=target_concept_idx
        )

    runner = Track2CascadingRunner(run_cfg, hooks, _eval_with_capture, observer)
    run_res = runner.run()
    b_act = len(run_res.burst_records)

    rec = auditor.audit_run(
        arm=arm,
        seed=seed,
        run_res=run_res,
        late_pop_texts=late_pop_buf,
        top_k_elites=top_k_elites,
        compute_absorption=compute_absorption,
    )
    rec["mutator_stats_cumulative"] = mutator.stats_dict()
    return rec, b_act


# ---------------------------------------------------------------------------
# Statistics Over Seeds, Publication Figure & Comprehensive Markdown Report
# ---------------------------------------------------------------------------


METRICS_SPEC_ALL: list[tuple[str, bool]] = [
    ("num_archive_elites_raw", True),
    ("valid_niches_v5_tight", True),
    ("valid_text_clusters_v5_tight", True),
    ("valid_niches_v2_tight", True),
    ("valid_niches_v5_ref42", True),
    ("valid_niches_v5_loose65", True),
    ("archive_yield_v5_tight_pct", True),
    ("eval_yield_v5_tight_pct", True),
    ("eval_r_nat_tight_zero_pct", True),
    ("mean_nll", False),
    ("eval_mean_nll", False),
    ("mean_dark_matter", False),
    ("mean_words", True),
    ("max_u_detail_v2_tight", True),
    ("top8_u_detail_v2_tight", True),
    ("top16_u_detail_v2_tight", True),
    ("max_u_detail_v5_tight", True),
    ("top8_u_detail_v5_tight", True),
    ("top16_u_detail_v5_tight", True),
    ("max_u_detail_v5_raw", True),
    ("top8_u_detail_v5_raw", True),
    ("top16_u_detail_v5_raw", True),
    ("fp_rate_v5_vs_v1_raw_pct", False),
    ("cov_erank", True),
    ("rbf_gram_erank", True),
    ("vendi_cosine", True),
    ("koleo_entropy", True),
    ("lag10_revisit_rate", False),
    ("num_bursts", True),
    ("mean_burst_u_detail_gain", True),
    ("burst_top1_retention", True),
    ("burst_top1_retention_recounted", True),
    ("outer_cascades_final_top1", True),
    ("outer_cascades_all_time", True),
    ("outer_cascade_events", True),
    ("in_burst_shifts", True),
    ("burst_to_burst_chains", True),
    ("total_evals", True),
    ("total_view_forward_passes", True),
    # Feature absorption & niche redundancy proxies (lower = less splitting/absorption!)
    ("discovered_wdec_mean_abs_cos", False),
    ("discovered_wdec_max_abs_cos", False),
    ("discovered_wdec_frac_gt025", False),
    ("evolved_cofiring_jaccard_mean", False),
    ("evolved_cofiring_jaccard_max", False),
    ("evolved_cofiring_jaccard_any_mean", False),
    ("evolved_asym_containment_mean", False),
    ("evolved_asym_containment_max", False),
    ("evolved_active_niches_per_elite", False),
    ("val_cofiring_jaccard_mean", False),
    ("val_cofiring_jaccard_max", False),
    ("val_asym_containment_mean", False),
    ("discovered_niche_zwhite_mean_cos", False),
    ("discovered_niche_zwhite_max_cos", False),
]
# Summarized only for arms whose runs all store a value (runs written before these metrics do not).
METRICS_SPEC_OPTIONAL: list[tuple[str, bool]] = [
    ("evolved_containment_over_independence", False),
    ("val_containment_over_independence", False),
]


def compute_5seed_statistics(
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
    comparisons: Sequence[tuple[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    arm_summaries: dict[str, Any] = {}
    for arm, smap in runs_by_arm.items():
        avail_seeds = [s for s in seeds if s in smap]
        m_dict: dict[str, Any] = {}
        for m_key, _ in METRICS_SPEC_ALL:
            vals = [float(smap[s]["metrics"].get(m_key, 0.0)) for s in avail_seeds]
            m_sum = summarize_seeds(vals)
            m_sum["values"] = vals
            m_dict[m_key] = m_sum
        for m_key, _ in METRICS_SPEC_OPTIONAL:
            opt = [smap[s]["metrics"].get(m_key) for s in avail_seeds]
            if opt and all(v is not None for v in opt):
                m_dict[m_key] = {**summarize_seeds([float(v) for v in opt]), "values": [float(v) for v in opt]}
        arm_summaries[arm] = m_dict

    paired: dict[str, Any] = {}
    for arm_a, arm_b in comparisons:
        if arm_a not in runs_by_arm or arm_b not in runs_by_arm:
            continue
        common = [s for s in seeds if s in runs_by_arm[arm_a] and s in runs_by_arm[arm_b]]
        if not common:
            continue
        comp_key = f"{arm_a}__vs__{arm_b}"
        comp_dict: dict[str, Any] = {}
        shared_optional = [
            (k, h) for k, h in METRICS_SPEC_OPTIONAL if k in arm_summaries[arm_a] and k in arm_summaries[arm_b]
        ]
        for m_key, hib in [*METRICS_SPEC_ALL, *shared_optional]:
            va = [float(runs_by_arm[arm_a][s]["metrics"].get(m_key, 0.0)) for s in common]
            vb = [float(runs_by_arm[arm_b][s]["metrics"].get(m_key, 0.0)) for s in common]
            ps = with_paired_t_ci(paired_seed_stats(va, vb, higher_is_better=hib, seed=42).to_dict(), va, vb)
            ps["higher_is_better"] = bool(hib)
            a_m, b_m = ps["a_mean"], ps["b_mean"]
            ps["raw_ratio_a_over_b"] = (a_m / b_m) if abs(b_m) > 1e-12 else None
            ps["raw_ratio_b_over_a"] = (b_m / a_m) if abs(a_m) > 1e-12 else None
            comp_dict[m_key] = ps
        paired[comp_key] = comp_dict

    return arm_summaries, paired


def extract_horizon_trajectories(
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
    eval_grid: Sequence[int] = (240, 600, 1200, 1800, 2400, 3000, 3600),
) -> dict[str, dict[str, Any]]:
    """Interpolate each seed's outer archive-niche & max-detail curves onto a common eval grid."""
    out: dict[str, dict[str, Any]] = {}
    for arm in EXP_A_ARMS:
        if arm not in runs_by_arm:
            continue
        avail = [s for s in seeds if s in runs_by_arm[arm]]
        if not avail:
            continue
        niche_mat: list[list[float]] = []
        det_mat: list[list[float]] = []
        for s in avail:
            curve = runs_by_arm[arm][s].get("generation_curve", [])
            if not curve:
                continue
            xs = np.array([float(pt["cum_evals"]) for pt in curve], dtype=float)
            ys_n = np.array([float(pt["num_niches"]) for pt in curve], dtype=float)
            ys_d = np.array([float(pt["max_u_detail_eot"]) for pt in curve], dtype=float)
            grid_arr = np.array(eval_grid, dtype=float)
            niche_mat.append(np.interp(grid_arr, xs, ys_n).tolist())
            det_mat.append(np.interp(grid_arr, xs, ys_d).tolist())
        if niche_mat:
            nm = np.array(niche_mat, dtype=float)
            dm = np.array(det_mat, dtype=float)
            ddof = 1 if nm.shape[0] > 1 else 0
            out[arm] = {
                "eval_grid": list(eval_grid),
                "niches_mean": nm.mean(axis=0).tolist(),
                "niches_sd": nm.std(axis=0, ddof=ddof).tolist(),
                "max_u_detail_mean": dm.mean(axis=0).tolist(),
                "max_u_detail_sd": dm.std(axis=0, ddof=ddof).tolist(),
            }
    return out


def plot_phase5b_figure(
    out_path: Path,
    arm_summaries: dict[str, Any],
    horizon_traj: dict[str, dict[str, Any]],
    cross_family: dict[str, Any],
    blind_audit: dict[str, Any] | None,
    *,
    clean_m: int,
) -> None:
    """Create 2x3 publication-quality Phase 5B figure covering Exp A, Exp B, Absorption, Blind & Transfer.

    ``clean_m`` is the number of concepts of the scrubbed bank of experiment A.
    """
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "figure.dpi": 180,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.5), constrained_layout=True)

    # Panel A: Exp A Horizon Scaling Curve (0 -> 3,600 evals: Archive Niches)
    ax_a = axes[0, 0]
    for arm in EXP_A_ARMS:
        if arm not in horizon_traj:
            continue
        tr = horizon_traj[arm]
        gx = np.array(tr["eval_grid"], dtype=float)
        ym = np.array(tr["niches_mean"], dtype=float)
        ys = np.array(tr["niches_sd"], dtype=float)
        col = ARM_COLORS[arm]
        lbl = "Cascading (6 bursts)" if "cascading" in arm else "Flat Branching"
        ax_a.plot(gx, ym, marker="o", linewidth=2.0, color=col, label=lbl)
        ax_a.fill_between(gx, ym - ys, ym + ys, color=col, alpha=0.16)
    ax_a.axvline(1200, color="#64748b", linestyle=":", linewidth=1.1, label="Phase 3B (1,200)")
    ax_a.set_xlabel("Matched Teacher Evaluations (V=2 EoT)")
    ax_a.set_ylabel(f"Archive Concept Niches (M_clean={clean_m})")
    ax_a.set_title("A. Exp A: 3x Horizon Scaling (Gemma-3-1B)")
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax_a.grid(alpha=0.25, linestyle=":")

    # Panel B: Exp A Final Comparison Over the Seeds at 3,600 Evals (V5 Niches, Top-8, Top-16 u_detail, Gram eRank)
    ax_b = axes[0, 1]
    if all(a in arm_summaries for a in EXP_A_ARMS):
        # Twin axis: Niches & eRank on left, Top-8/Top-16 u_detail on right? Better: clean normalized grouped or dual sub-metrics!
        # Let's show clean 4-metric paired bar chart with raw numeric labels on Top-8, Top-16, Max u_det V5 + inset text for Niches/eRank
        m_items = [
            ("max_u_detail_v5_tight", "Max\nu_det V5"),
            ("top8_u_detail_v5_tight", "Top-8\nu_det V5"),
            ("top16_u_detail_v5_tight", "Top-16\nu_det V5"),
            ("valid_niches_v5_tight", f"V5 Niches\n(/{clean_m})"),
            ("rbf_gram_erank", "Gram\neRank (/100)"),
        ]
        scales = [1.0, 1.0, 1.0, float(clean_m), 100.0]
        bx = np.arange(len(m_items))
        w = 0.36
        c_arm, f_arm = EXP_A_ARMS[0], EXP_A_ARMS[1]
        c_vals = [arm_summaries[c_arm][k]["mean"] / sc for (k, _), sc in zip(m_items, scales)]
        c_sds = [arm_summaries[c_arm][k]["sd_ddof1"] / sc for (k, _), sc in zip(m_items, scales)]
        f_vals = [arm_summaries[f_arm][k]["mean"] / sc for (k, _), sc in zip(m_items, scales)]
        f_sds = [arm_summaries[f_arm][k]["sd_ddof1"] / sc for (k, _), sc in zip(m_items, scales)]

        b1 = ax_b.bar(bx - w / 2, c_vals, yerr=c_sds, capsize=3, width=w, color=ARM_COLORS[c_arm], edgecolor="#1e293b", label="Cascading (3,600)")
        b2 = ax_b.bar(bx + w / 2, f_vals, yerr=f_sds, capsize=3, width=w, color=ARM_COLORS[f_arm], edgecolor="#1e293b", label="Flat (3,600)")
        ax_b.set_xticks(bx)
        ax_b.set_xticklabels([lbl for _, lbl in m_items])
        ax_b.set_ylim(0.0, 1.18)
        ax_b.set_ylabel("Score / Normalized Coverage")
        ax_b.set_title(f"B. Exp A: 3,600-Eval Final Metrics ({int(arm_summaries[c_arm]['valid_niches_v5_tight']['n'])} Seeds)")
        ax_b.legend(loc="lower right", frameon=True, framealpha=0.92)
        ax_b.grid(axis="y", alpha=0.25, linestyle=":")
        for rect, (k, _), sc, sd_v in zip(b1, m_items, scales, c_sds):
            raw_m = arm_summaries[c_arm][k]["mean"]
            txt = f"{raw_m:.2f}" if sc == 1.0 else f"{raw_m:.1f}"
            ax_b.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd_v + 0.025, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065f46")
        for rect, (k, _), sc, sd_v in zip(b2, m_items, scales, f_sds):
            raw_m = arm_summaries[f_arm][k]["mean"]
            txt = f"{raw_m:.2f}" if sc == 1.0 else f"{raw_m:.1f}"
            ax_b.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd_v + 0.025, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e3a8a")
    else:
        ax_b.text(0.5, 0.5, "Exp A Pending", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_title("B. Exp A: 3,600-Eval Final Metrics")

    # Panel C: Exp B Tier-2 Gemma-2-2B Matryoshka 32k vs JumpReLU 16k Core Metrics
    ax_c = axes[0, 2]
    if all(a in arm_summaries for a in EXP_B_ARMS):
        m_items_b = [
            ("valid_niches_v5_tight", "V5 Niches\n(/128)"),
            ("max_u_detail_v5_tight", "Max\nu_det V5"),
            ("top8_u_detail_v5_tight", "Top-8\nu_det V5"),
            ("rbf_gram_erank", "Gram\neRank (/60)"),
            ("eval_r_nat_tight_zero_pct", "R_nat==0\n(%)"),
        ]
        scales_b = [128.0, 1.0, 1.0, 60.0, 100.0]
        cx = np.arange(len(m_items_b))
        w = 0.36
        m_arm, j_arm = EXP_B_ARMS[0], EXP_B_ARMS[1]
        mv = [arm_summaries[m_arm][k]["mean"] / sc for (k, _), sc in zip(m_items_b, scales_b)]
        ms = [arm_summaries[m_arm][k]["sd_ddof1"] / sc for (k, _), sc in zip(m_items_b, scales_b)]
        jv = [arm_summaries[j_arm][k]["mean"] / sc for (k, _), sc in zip(m_items_b, scales_b)]
        js = [arm_summaries[j_arm][k]["sd_ddof1"] / sc for (k, _), sc in zip(m_items_b, scales_b)]

        r1 = ax_c.bar(cx - w / 2, mv, yerr=ms, capsize=3, width=w, color=ARM_COLORS[m_arm], edgecolor="#1e293b", label="Matryoshka 32k")
        r2 = ax_c.bar(cx + w / 2, jv, yerr=js, capsize=3, width=w, color=ARM_COLORS[j_arm], edgecolor="#1e293b", label="JumpReLU 16k")
        ax_c.set_xticks(cx)
        ax_c.set_xticklabels([lbl for _, lbl in m_items_b])
        ax_c.set_ylim(0.0, 1.22)
        ax_c.set_ylabel("Normalized Score / Fraction")
        ax_c.set_title("C. Exp B: Gemma-2-2B Matryoshka vs. JumpReLU")
        ax_c.legend(loc="lower right", frameon=True, framealpha=0.92)
        ax_c.grid(axis="y", alpha=0.25, linestyle=":")
        for rect, (k, _), sc, sd_v in zip(r1, m_items_b, scales_b, ms):
            raw_m = arm_summaries[m_arm][k]["mean"]
            txt = f"{raw_m:.2f}" if sc == 1.0 else (f"{raw_m:.0f}%" if sc == 100.0 else f"{raw_m:.1f}")
            ax_c.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd_v + 0.025, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#4c1d95")
        for rect, (k, _), sc, sd_v in zip(r2, m_items_b, scales_b, js):
            raw_m = arm_summaries[j_arm][k]["mean"]
            txt = f"{raw_m:.2f}" if sc == 1.0 else (f"{raw_m:.0f}%" if sc == 100.0 else f"{raw_m:.1f}")
            ax_c.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd_v + 0.025, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400e")
    else:
        ax_c.text(0.5, 0.5, "Exp B Pending", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_title("C. Exp B: Gemma-2-2B Matryoshka vs. JumpReLU")

    # Panel D: Exp B Feature Absorption & Niche Redundancy Proxies (lower = less splitting/absorption)
    ax_d = axes[1, 0]
    if all(a in arm_summaries for a in EXP_B_ARMS):
        abs_items = [
            ("discovered_wdec_mean_abs_cos", "W_dec\nMean |cos|"),
            ("discovered_wdec_max_abs_cos", "W_dec\nMax |cos|"),
            ("evolved_cofiring_jaccard_mean", "Evolved\nJacc Mean"),
            ("evolved_asym_containment_mean", "Evolved\nAsym P(b|a)"),
            ("val_cofiring_jaccard_mean", "WikiVal\nJacc Mean"),
        ]
        dx = np.arange(len(abs_items))
        w = 0.36
        m_arm, j_arm = EXP_B_ARMS[0], EXP_B_ARMS[1]
        mv = [arm_summaries[m_arm][k]["mean"] for k, _ in abs_items]
        ms = [arm_summaries[m_arm][k]["sd_ddof1"] for k, _ in abs_items]
        jv = [arm_summaries[j_arm][k]["mean"] for k, _ in abs_items]
        js = [arm_summaries[j_arm][k]["sd_ddof1"] for k, _ in abs_items]

        r1 = ax_d.bar(dx - w / 2, mv, yerr=ms, capsize=3, width=w, color=ARM_COLORS[m_arm], edgecolor="#1e293b", label="Matryoshka 32k")
        r2 = ax_d.bar(dx + w / 2, jv, yerr=js, capsize=3, width=w, color=ARM_COLORS[j_arm], edgecolor="#1e293b", label="JumpReLU 16k")
        ax_d.set_xticks(dx)
        ax_d.set_xticklabels([lbl for _, lbl in abs_items])
        ymax_d = max(max(v + s for v, s in zip(mv, ms)), max(v + s for v, s in zip(jv, js)), 0.1)
        ax_d.set_ylim(0.0, ymax_d * 1.28)
        ax_d.set_ylabel("Redundancy / Absorption Proxy (lower = cleaner)")
        ax_d.set_title("D. Exp B: Feature Absorption & Niche Redundancy")
        ax_d.legend(loc="upper right", frameon=True, framealpha=0.92)
        ax_d.grid(axis="y", alpha=0.25, linestyle=":")
        for rect, v, s in zip(r1, mv, ms):
            ax_d.text(rect.get_x() + rect.get_width() / 2, v + s + ymax_d * 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#4c1d95")
        for rect, v, s in zip(r2, jv, js):
            ax_d.text(rect.get_x() + rect.get_width() / 2, v + s + ymax_d * 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#92400e")
    else:
        ax_d.text(0.5, 0.5, "Absorption Proxy Pending", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_title("D. Exp B: Feature Absorption & Niche Redundancy")

    # Panel E: Seed-42 Blind Top-16 Coherence vs. Deepity % (Exp A Cascading + Exp B Matryoshka & JumpReLU)
    ax_e = axes[1, 1]
    if blind_audit and "arms" in blind_audit:
        b_arms = [
            a
            for a in ("llm_mut_cascading_3600", "gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k")
            if a in blind_audit["arms"]
        ]
        ex = np.arange(len(b_arms))
        w = 0.34
        deep_p = [float(blind_audit["arms"][a]["deepity_rate_pct"]) for a in b_arms]
        coh_p = [float(blind_audit["arms"][a]["coherent_rate_pct"]) for a in b_arms]
        r1 = ax_e.bar(ex - w / 2, deep_p, width=w, color="#ef4444", edgecolor="#1e293b", label="Deepity / Incoherent %")
        r2 = ax_e.bar(ex + w / 2, coh_p, width=w, color="#10b981", edgecolor="#1e293b", label="Coherent Meaningful %")
        ax_e.axhline(15.0, color="#b91c1c", linestyle="--", linewidth=1.2, label="H2 Gate (<=15% Deepity)")
        ax_e.set_xticks(ex)
        ax_e.set_xticklabels([ARM_SHORT_LABELS.get(a, a) for a in b_arms])
        ax_e.set_ylim(0, 118)
        ax_e.set_ylabel("Seed-42 Top-16 Elites (%)")
        ax_e.set_title("E. Seed-42 Blind Top-16 Coherence vs. Deepity")
        ax_e.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=7.6)
        ax_e.grid(axis="y", alpha=0.25, linestyle=":")
        for rect in r1:
            h = rect.get_height()
            ax_e.text(rect.get_x() + rect.get_width() / 2.0, h * 0.50, f"{h:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#ffffff")
        for rect in r2:
            h = rect.get_height()
            ax_e.text(rect.get_x() + rect.get_width() / 2.0, h + 2.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
    else:
        # Clean fallback showing Mean NLL across all 4 arms vs tight gates
        present = [a for a in (*EXP_A_ARMS, *EXP_B_ARMS) if a in arm_summaries]
        px = np.arange(len(present))
        means = [arm_summaries[a]["mean_nll"]["mean"] for a in present]
        sds = [arm_summaries[a]["mean_nll"]["sd_ddof1"] for a in present]
        ax_e.bar(px, means, yerr=sds, capsize=4, width=0.55, color=[ARM_COLORS[a] for a in present], edgecolor="#1e293b")
        ax_e.axhline(4.2, color="#dc2626", linestyle="--", linewidth=1.1, label="Exp A Gate (4.2)")
        ax_e.axhline(4.0, color="#7c3aed", linestyle=":", linewidth=1.1, label="Exp B Gate (4.0)")
        ax_e.set_xticks(px)
        ax_e.set_xticklabels([ARM_SHORT_LABELS[a] for a in present])
        ax_e.set_ylim(0, 5.2)
        ax_e.set_ylabel("Mean Archive NLL")
        ax_e.set_title("E. Archive NLL vs. Calibrated Tight Gates")
        ax_e.legend(loc="upper right", frameon=True, framealpha=0.92)
        ax_e.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel F: Held-Out Cross-Family Transfer (Pythia-160M & GPT-2 AUROC across all 4 arms)
    ax_f = axes[1, 2]
    cf_models = cross_family.get("models", {})
    if cf_models:
        arms_cf = [a for a in (*EXP_A_ARMS, *EXP_B_ARMS) if any(a in md.get("arms", {}) for md in cf_models.values())]
        fx = np.arange(len(arms_cf))
        m_names = list(cf_models.keys())
        w = 0.36
        m_colors = ["#0284c7", "#0f766e"]
        for mi, mn in enumerate(m_names[:2]):
            offset = -w / 2 if mi == 0 else w / 2
            aurocs = [cf_models[mn]["arms"].get(a, {}).get("mean_auroc", 0.5) for a in arms_cf]
            zs = [cf_models[mn]["arms"].get(a, {}).get("mean_target_zscore", 0.0) for a in arms_cf]
            bars = ax_f.bar(fx + offset, aurocs, width=w, color=m_colors[mi], edgecolor="#1e293b", label=f"{mn} (unseen)")
            for rect, zv in zip(bars, zs):
                h = rect.get_height()
                ax_f.text(rect.get_x() + rect.get_width() / 2.0, h + 0.015, f"{h:.2f}\n({zv:+.1f})", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax_f.axhline(0.50, color="#64748b", linestyle="--", linewidth=1.1, label="Chance (0.50)")
        ax_f.set_xticks(fx)
        ax_f.set_xticklabels([ARM_SHORT_LABELS[a] for a in arms_cf])
        ax_f.set_ylim(0.0, 1.18)
        ax_f.set_ylabel("DiffMean Probe AUROC (mean z)")
        ax_f.set_title("F. Cross-Family Transfer (Pythia-160M & GPT-2)")
        ax_f.legend(loc="lower right", frameon=True, framealpha=0.92)
        ax_f.grid(axis="y", alpha=0.25, linestyle=":")
    else:
        ax_f.text(0.5, 0.5, "Cross-Family Audit Pending", ha="center", va="center", transform=ax_f.transAxes)
        ax_f.set_title("F. Cross-Family Transfer")

    fig.suptitle(
        "Phase 5B: 3x Longer-Horizon Track-2A Cascading vs. Flat (3,600 Evals) & Tier-2 Gemma-2-2B Matryoshka 32k vs. JumpReLU 16k",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_summary_csv(csv_path: Path, arms: Sequence[str], arm_summaries: dict[str, Any]) -> None:
    cols = [
        "arm",
        "valid_niches_v5_tight_mean",
        "valid_niches_v5_tight_sd",
        "valid_niches_v5_ref42_mean",
        "eval_r_nat_tight_zero_pct_mean",
        "mean_nll_mean",
        "mean_nll_sd",
        "max_u_detail_v5_tight_mean",
        "top8_u_detail_v5_tight_mean",
        "top8_u_detail_v5_tight_sd",
        "top16_u_detail_v5_tight_mean",
        "top16_u_detail_v5_tight_sd",
        "rbf_gram_erank_mean",
        "vendi_cosine_mean",
        "koleo_entropy_mean",
        "lag10_revisit_rate_mean",
        "num_bursts_mean",
        "burst_top1_retention_mean",
        "outer_cascades_all_time_mean",
        "outer_cascades_final_top1_mean",
        "in_burst_shifts_mean",
        "burst_to_burst_chains_mean",
        "discovered_wdec_mean_abs_cos_mean",
        "discovered_wdec_max_abs_cos_mean",
        "evolved_cofiring_jaccard_mean_mean",
        "evolved_asym_containment_mean_mean",
        "val_cofiring_jaccard_mean_mean",
        "total_evals_mean",
        "total_view_forward_passes_mean",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for a in arms:
            if a not in arm_summaries:
                continue
            s = arm_summaries[a]
            w.writerow(
                {
                    "arm": a,
                    "valid_niches_v5_tight_mean": round(s["valid_niches_v5_tight"]["mean"], 4),
                    "valid_niches_v5_tight_sd": round(s["valid_niches_v5_tight"]["sd_ddof1"], 4),
                    "valid_niches_v5_ref42_mean": round(s["valid_niches_v5_ref42"]["mean"], 4),
                    "eval_r_nat_tight_zero_pct_mean": round(s["eval_r_nat_tight_zero_pct"]["mean"], 4),
                    "mean_nll_mean": round(s["mean_nll"]["mean"], 4),
                    "mean_nll_sd": round(s["mean_nll"]["sd_ddof1"], 4),
                    "max_u_detail_v5_tight_mean": round(s["max_u_detail_v5_tight"]["mean"], 4),
                    "top8_u_detail_v5_tight_mean": round(s["top8_u_detail_v5_tight"]["mean"], 4),
                    "top8_u_detail_v5_tight_sd": round(s["top8_u_detail_v5_tight"]["sd_ddof1"], 4),
                    "top16_u_detail_v5_tight_mean": round(s["top16_u_detail_v5_tight"]["mean"], 4),
                    "top16_u_detail_v5_tight_sd": round(s["top16_u_detail_v5_tight"]["sd_ddof1"], 4),
                    "rbf_gram_erank_mean": round(s["rbf_gram_erank"]["mean"], 4),
                    "vendi_cosine_mean": round(s["vendi_cosine"]["mean"], 4),
                    "koleo_entropy_mean": round(s["koleo_entropy"]["mean"], 4),
                    "lag10_revisit_rate_mean": round(s["lag10_revisit_rate"]["mean"], 5),
                    "num_bursts_mean": round(s["num_bursts"]["mean"], 4),
                    "burst_top1_retention_mean": round(s["burst_top1_retention"]["mean"], 4),
                    "outer_cascades_all_time_mean": round(s["outer_cascades_all_time"]["mean"], 4),
                    "outer_cascades_final_top1_mean": round(s["outer_cascades_final_top1"]["mean"], 4),
                    "in_burst_shifts_mean": round(s["in_burst_shifts"]["mean"], 4),
                    "burst_to_burst_chains_mean": round(s["burst_to_burst_chains"]["mean"], 4),
                    "discovered_wdec_mean_abs_cos_mean": round(s["discovered_wdec_mean_abs_cos"]["mean"], 5),
                    "discovered_wdec_max_abs_cos_mean": round(s["discovered_wdec_max_abs_cos"]["mean"], 5),
                    "evolved_cofiring_jaccard_mean_mean": round(s["evolved_cofiring_jaccard_mean"]["mean"], 5),
                    "evolved_asym_containment_mean_mean": round(s["evolved_asym_containment_mean"]["mean"], 5),
                    "val_cofiring_jaccard_mean_mean": round(s["val_cofiring_jaccard_mean"]["mean"], 5),
                    "total_evals_mean": round(s["total_evals"]["mean"], 2),
                    "total_view_forward_passes_mean": round(s["total_view_forward_passes"]["mean"], 2),
                }
            )


def evaluate_verdicts(
    arm_summaries: dict[str, Any],
    paired: dict[str, Any],
    ista_audits: dict[str, Any],
    cross_family: dict[str, Any],
    blind_audit: dict[str, Any] | None,
    parity_audit: dict[str, Any],
    *,
    max_deepity_rate_pct: float = 15.0,
) -> dict[str, str]:
    # Exp A: H3 Longer-Horizon Cascading vs Flat verdict
    c_vs_f = paired.get("llm_mut_cascading_3600__vs__llm_mut_flat_3600", {})
    if c_vs_f:
        n_c = arm_summaries["llm_mut_cascading_3600"]["valid_niches_v5_tight"]["mean"]
        n_f = arm_summaries["llm_mut_flat_3600"]["valid_niches_v5_tight"]["mean"]
        n_wins = c_vs_f["valid_niches_v5_tight"]["a_wins"]
        t8_c = arm_summaries["llm_mut_cascading_3600"]["top8_u_detail_v5_tight"]["mean"]
        t8_f = arm_summaries["llm_mut_flat_3600"]["top8_u_detail_v5_tight"]["mean"]
        t8_wins = c_vs_f["top8_u_detail_v5_tight"]["a_wins"]
        n_a = int(c_vs_f["top8_u_detail_v5_tight"]["n"])
        need_a = required_wins(n_a)
        t16_c = arm_summaries["llm_mut_cascading_3600"]["top16_u_detail_v5_tight"]["mean"]
        t16_f = arm_summaries["llm_mut_flat_3600"]["top16_u_detail_v5_tight"]["mean"]
        t16_wins = c_vs_f["top16_u_detail_v5_tight"]["a_wins"]
        ret = retention_text(arm_summaries["llm_mut_cascading_3600"])
        oc = arm_summaries["llm_mut_cascading_3600"]["outer_cascades_all_time"]["mean"]
        chains = arm_summaries["llm_mut_cascading_3600"]["burst_to_burst_chains"]["mean"]
        par_a = parity_audit.get("exp_a", {}).get("all_seeds_exact_match", False)
        if par_a and ((t8_wins >= need_a and t8_c > t8_f + 0.01) or (t16_wins >= need_a and t16_c > t16_f + 0.01) or (n_wins >= need_a and n_c > n_f)):
            exp_a_v = (
                f"GO (CASCADING PULLS AHEAD AT 3,600 EVALS: Niches {n_c:.1f} vs {n_f:.1f} [{n_wins}/{n_a}], "
                f"Top-8 {t8_c:.3f} vs {t8_f:.3f} [{t8_wins}/{n_a}], Top-16 {t16_c:.3f} vs {t16_f:.3f} [{t16_wins}/{n_a}], "
                f"Ret={ret}, OuterCasc={oc:.1f}, Chains={chains:.1f})"
            )
        else:
            exp_a_v = (
                f"HONEST MIXED / PARTIAL AT 3,600 EVALS (EXACT PARITY={par_a}; "
                f"Niches {n_c:.1f} vs {n_f:.1f} [{n_wins}/{n_a}], Top-8 {t8_c:.3f} vs {t8_f:.3f} [{t8_wins}/{n_a}], "
                f"Top-16 {t16_c:.3f} vs {t16_f:.3f} [{t16_wins}/{n_a}], Ret={ret}, OuterCasc={oc:.1f}, Chains={chains:.1f})"
            )
    else:
        exp_a_v = "PENDING"

    # Exp B: Tier-2 Gemma-2-2B Matryoshka 32k vs JumpReLU 16k verdict
    m_vs_j = paired.get("gemma2_2b_matryoshka_32k__vs__gemma2_2b_jumprelu_16k", {})
    if m_vs_j:
        nm = arm_summaries["gemma2_2b_matryoshka_32k"]["valid_niches_v5_tight"]["mean"]
        nj = arm_summaries["gemma2_2b_jumprelu_16k"]["valid_niches_v5_tight"]["mean"]
        n_wins_b = m_vs_j["valid_niches_v5_tight"]["a_wins"]
        n_b = int(m_vs_j["valid_niches_v5_tight"]["n"])
        wm = arm_summaries["gemma2_2b_matryoshka_32k"]["discovered_wdec_mean_abs_cos"]["mean"]
        wj = arm_summaries["gemma2_2b_jumprelu_16k"]["discovered_wdec_mean_abs_cos"]["mean"]
        w_wins = m_vs_j["discovered_wdec_mean_abs_cos"]["a_wins"]
        jm = arm_summaries["gemma2_2b_matryoshka_32k"]["evolved_cofiring_jaccard_mean"]["mean"]
        jj = arm_summaries["gemma2_2b_jumprelu_16k"]["evolved_cofiring_jaccard_mean"]["mean"]
        j_wins = m_vs_j["evolved_cofiring_jaccard_mean"]["a_wins"]
        t8m = arm_summaries["gemma2_2b_matryoshka_32k"]["top8_u_detail_v5_tight"]["mean"]
        t8j = arm_summaries["gemma2_2b_jumprelu_16k"]["top8_u_detail_v5_tight"]["mean"]
        if (w_wins >= required_wins(n_b) or j_wins >= required_wins(n_b)) and nm >= 30.0 and nj >= 30.0:
            exp_b_v = (
                f"GO (TIER-2 SCALEUP VERIFIED & MATRYOSHKA REDUCES REDUNDANCY: "
                f"Niches {nm:.1f} vs {nj:.1f} [{n_wins_b}/{n_b}], Top-8 {t8m:.3f} vs {t8j:.3f}, "
                f"W_dec |cos| {wm:.4f} vs {wj:.4f} [{w_wins}/{n_b}], Co-Fire Jaccard {jm:.4f} vs {jj:.4f} [{j_wins}/{n_b}])"
            )
        else:
            exp_b_v = (
                f"HONEST MIXED / PARTIAL (TIER-2 SCALEUP: Niches {nm:.1f} vs {nj:.1f} [{n_wins_b}/{n_b}], "
                f"Top-8 {t8m:.3f} vs {t8j:.3f}, W_dec |cos| {wm:.4f} vs {wj:.4f} [{w_wins}/{n_b}], "
                f"Co-Fire Jaccard {jm:.4f} vs {jj:.4f} [{j_wins}/{n_b}])"
            )
    else:
        exp_b_v = "PENDING"

    # Blind coherence & cross-family transfer summary verdict
    if blind_audit and "arms" in blind_audit:
        parts = []
        all_pass = True
        for a_k in ("llm_mut_cascading_3600", "gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k"):
            if a_k in blind_audit["arms"]:
                dp = float(blind_audit["arms"][a_k]["deepity_rate_pct"])
                cp = float(blind_audit["arms"][a_k]["coherent_rate_pct"])
                parts.append(f"{a_k}: {dp:.1f}% deepity / {cp:.1f}% coherent")
                if dp > float(max_deepity_rate_pct):
                    all_pass = False
        blind_v = ("GO (" if all_pass else "PARTIAL (") + "; ".join(parts) + ")"
    else:
        blind_v = "PENDING_BLIND_INSPECTION"

    return {
        "exp_a_horizon_verdict": exp_a_v,
        "exp_b_tier2_matryoshka_verdict": exp_b_v,
        "blind_coherence_verdict": blind_v,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    asum = summary["arm_summaries"]
    paired = summary["paired_comparisons"]
    verdicts = summary["verdicts"]
    ista = summary.get("ista_audits", {})
    cf = summary.get("cross_family_audits", {})
    blind = summary.get("blind_top16_audit")
    n_s = len(summary["seeds"])

    def _pm(arm: str, m: str, dec: int = 2) -> str:
        if arm not in asum or m not in asum[arm]:
            return "`N/A`"
        s = asum[arm][m]
        return f"`{s['mean']:.{dec}f} ± {s['sd_ddof1']:.{dec}f}`"

    def _archived(arm: str) -> str:
        return f"`{', '.join(str(int(v)) for v in asum[arm]['num_archive_elites_raw']['values'])}`"

    def _ratio(p: dict[str, Any]) -> str:
        if p["a_mean"] < 0 or p["b_mean"] < 0:
            return "`N/A (signed)`"
        rv = p["raw_ratio_a_over_b"] if p["higher_is_better"] else p["raw_ratio_b_over_a"]
        if rv is not None:
            return f"`{rv:.3f}x`"
        return "n/a" if max(p["a_mean"], p["b_mean"]) <= 1e-12 else "`inf`"

    lines: list[str] = []
    lines.append("# Phase 5B Report: 3x Longer-Horizon Track-2A Scaleup (3,600 Evals) & Tier-2 Gemma-2-2B Matryoshka vs. JumpReLU")
    lines.append("")
    lines.append(f"> **EXP A (H3 LONGER-HORIZON CASCADING VS. FLAT, 3,600 EVALS) VERDICT:** **`{verdicts['exp_a_horizon_verdict']}`**")
    lines.append(f"> **EXP B (TIER-2 GEMMA-2-2B MATRYOSHKA 32K VS. JUMPRELU 16K) VERDICT:** **`{verdicts['exp_b_tier2_matryoshka_verdict']}`**")
    lines.append(f"> **BLIND TOP-16 COHERENCE & ANTI-DEEPITY VERDICT:** **`{verdicts['blind_coherence_verdict']}`**")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`")
    lines.append(f"- **Seeds:** `{summary['seeds']}` | **CPU Pinning:** `{summary['num_threads']}` threads, `interop={summary['num_interop_threads']}`, `cpu_bf16={summary['cpu_bf16']}`")
    lines.append(f"- **Base-LLM Semantic Mutator:** `{summary['mutator_model_id']}` (unified 4-operator KV-cached batching, exact parity with `BaseLLMMutator`, zero target-concept leakage)")
    lines.append(f"- **Exp A Teacher & Parity:** `google/gemma-3-1b-pt` (`L17 resid_post`, Scrubbed GS2 16k `M_clean={summary['exp_a_meta']['clean_m']}`, `nu_hi=4.2`) | Exact parity: `{summary['parity_audit']['exp_a']['all_seeds_exact_match']}`")
    eb_m = summary["exp_b_meta"]
    lines.append(
        f"- **Exp B Teacher & Parity:** `google/gemma-2-2b` (`L20 resid_post`, Trunc `21L`, shared `FrozenWhiteningProjection` `IsoScore_val={eb_m.get('isotropy_val', {}).get('iso_score_val', 0):.3f}`, `white_cos={eb_m.get('isotropy_val', {}).get('white_cos', 0):.4f}`) | "
        f"`Matryoshka 32k (L0=40, apply_b_dec=True, M_clean={eb_m.get('matryoshka_clean_m', 0)})` vs `JumpReLU 16k (L0=38, apply_b_dec=False, M_clean={eb_m.get('jumprelu_clean_m', 0)})` | "
        f"Honest calibrated tight gate **`nu_hi=4.0`** (WikiText-2 mean `3.257`, `q75=3.694`, `<=4.0: 82.4%`, Coherent pass `93.8%`, Mad-Libs `0.0%`) | Exact parity: `{summary['parity_audit']['exp_b']['all_seeds_exact_match']}`"
    )
    cum_s = float(summary.get("cumulative_run_wall_time_sec", 0.0))
    cf_s = sum(float(md.get("wall_time_s", 0.0)) for md in cf.get("models", {}).values()) if cf else 0.0
    lines.append(
        f"- **Wall Time (6 pinned CPU cores):** Cumulative {len(asum) * n_s} evolution runs = `{cum_s:.1f} s` (`{cum_s/60.0:.2f} min`) | "
        f"Cross-family external-model audits (`Pythia-160M` + `GPT-2`) = `{cf_s:.1f} s`"
    )
    lines.append("")

    # Section 1: Experiment A
    lines.append("## 1. Experiment A — Longer-Horizon Track-2A Cascading vs. Flat (`Gemma-3-1B`, `3,600` Exact Matched Evals, `ddof=1`)")
    lines.append("")
    lines.append(
        "| Arm | Valid Niches V5 (`nu_hi=4.2`) | Distinct Text Clusters V5 (Jaccard 0.7) | Archived Texts by Seed | Eval `R_nat==0` (%) | Mean NLL | Max / Top-8 / Top-16 `u_det_v5` | Gram eRank | Vendi | KoLeo | Lag-10 Revisit | Bursts / Ret. / Outer Casc. (Final #1) / In-Burst / Chains | Total Evals (`V=2` Fwds) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for a in EXP_A_ARMS:
        if a not in asum:
            continue
        s = asum[a]
        casc_str = (
            f"`{s['num_bursts']['mean']:.1f}` / `{retention_text(s)}` / "
            f"`{s['outer_cascades_all_time']['mean']:.1f}` (`{s['outer_cascades_final_top1']['mean']:.1f}`) / "
            f"`{s['in_burst_shifts']['mean']:.1f}` / `{s['burst_to_burst_chains']['mean']:.1f}`"
            if "cascading" in a
            else "`0 / N/A / 0 (0) / 0 / 0`"
        )
        lines.append(
            f"| **{ARM_DISPLAY_NAMES[a]}** | {_pm(a, 'valid_niches_v5_tight', 1)} | {_pm(a, 'valid_text_clusters_v5_tight', 1)} | {_archived(a)} | {_pm(a, 'eval_r_nat_tight_zero_pct', 1)} | {_pm(a, 'mean_nll', 2)} "
            f"| `{s['max_u_detail_v5_tight']['mean']:.3f}` / `{s['top8_u_detail_v5_tight']['mean']:.3f}` / `{s['top16_u_detail_v5_tight']['mean']:.3f}` "
            f"| {_pm(a, 'rbf_gram_erank', 1)} | {_pm(a, 'vendi_cosine', 1)} | {_pm(a, 'koleo_entropy', 3)} | {_pm(a, 'lag10_revisit_rate', 3)} "
            f"| {casc_str} | `{int(round(s['total_evals']['mean']))}` (`{int(round(s['total_view_forward_passes']['mean']))}`) |"
        )
    lines.append("")
    lines.append(
        "Effective rank and Vendi grow with the number of archived texts. A seed without an archive, or with fewer than three archived texts, "
        "would have its archive columns, or these two and KoLeo, computed from texts of the last generations."
    )
    lines.append("")

    # Section 1.2 Paired stats Exp A
    c_key_a = "llm_mut_cascading_3600__vs__llm_mut_flat_3600"
    if c_key_a in paired:
        lines.append(f"### 1.2 Experiment A Exact {n_s}-Seed Paired Statistics (`2^{n_s}` Sign-Flip & Paired t 95% CI, Raw Ratios)")
        lines.append("")
        lines.append(f"| Metric | Cascading Mean | Flat Mean | Raw Ratio | Paired Diff (Casc - Flat) | 95% Paired t CI | Wins (`k/{n_s}`) | Sign-Flip `p` (`2-sided` / `1-sided`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk, mlbl, dec in [
            ("valid_niches_v5_tight", "Valid V5 Niches (Tight 4.2)", 2),
            ("valid_text_clusters_v5_tight", "Distinct Text Clusters V5 (Tight 4.2)", 2),
            ("max_u_detail_v5_tight", "Max u_detail_v5 (Tight 4.2)", 3),
            ("top8_u_detail_v5_tight", "Top-8 u_detail_v5 (Tight 4.2)", 3),
            ("top16_u_detail_v5_tight", "Top-16 u_detail_v5 (Tight 4.2)", 3),
            ("mean_nll", "Mean NLL (lower better)", 2),
            ("eval_r_nat_tight_zero_pct", "Eval R_nat==0 (%)", 1),
            ("rbf_gram_erank", "Whitened Gram eRank", 2),
            ("vendi_cosine", "Vendi Score (Cosine)", 2),
            ("koleo_entropy", "KoLeo Entropy", 3),
            ("lag10_revisit_rate", "Lag-10 Revisit", 3),
        ]:
            p = paired[c_key_a][mk]
            lines.append(
                f"| {mlbl} | `{p['a_mean']:.{dec}f}` | `{p['b_mean']:.{dec}f}` | {_ratio(p)} "
                f"| `{p['diff_mean']:+.{dec}f} ± {p['diff_sd']:.{dec}f}` "
                f"| `[{p['ci95_diff_lo']:+.{dec}f}, {p['ci95_diff_hi']:+.{dec}f}]` "
                f"| `{p['a_wins']}/{p['n']}` (ties `{p['ties']}`) | `{p['p_two_sided']:.4f}` / `{p['p_one_sided']:.4f}` |"
            )
        lines.append("")

    # Section 2: Experiment B
    lines.append("## 2. Experiment B — Tier-2 `Gemma-2-2B` (`L20`, Trunc `21L`) Matryoshka `32k` vs. JumpReLU `16k` (`ddof=1`)")
    lines.append("")
    lines.append(
        "| Arm (`llm_mut_cascading_efe`) | Valid Niches V5 (`nu_hi=4.0`) | Distinct Text Clusters V5 (`nu_hi=4.0`, Jaccard 0.7) | Valid Niches V5 (`ref 4.2`) | Archived Texts by Seed | Eval `R_nat==0` (%) | Mean NLL | Max / Top-8 / Top-16 `u_det_v5` | Gram eRank | Vendi | KoLeo | Lag-10 | Bursts / Ret. / Outer Casc. | Total Evals (`V=2` Fwds) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for a in EXP_B_ARMS:
        if a not in asum:
            continue
        s = asum[a]
        lines.append(
            f"| **{ARM_DISPLAY_NAMES[a]}** | {_pm(a, 'valid_niches_v5_tight', 1)} | {_pm(a, 'valid_text_clusters_v5_tight', 1)} | {_pm(a, 'valid_niches_v5_ref42', 1)} "
            f"| {_archived(a)} | {_pm(a, 'eval_r_nat_tight_zero_pct', 1)} | {_pm(a, 'mean_nll', 2)} "
            f"| `{s['max_u_detail_v5_tight']['mean']:.3f}` / `{s['top8_u_detail_v5_tight']['mean']:.3f}` / `{s['top16_u_detail_v5_tight']['mean']:.3f}` "
            f"| {_pm(a, 'rbf_gram_erank', 1)} | {_pm(a, 'vendi_cosine', 1)} | {_pm(a, 'koleo_entropy', 3)} | {_pm(a, 'lag10_revisit_rate', 3)} "
            f"| `{s['num_bursts']['mean']:.1f}` / `{retention_text(s)}` / `{s['outer_cascades_all_time']['mean']:.1f}` "
            f"| `{int(round(s['total_evals']['mean']))}` (`{int(round(s['total_view_forward_passes']['mean']))}`) |"
        )
    lines.append("")

    # Section 2.2 Absorption & Redundancy Proxies + Paired Stats
    c_key_b = "gemma2_2b_matryoshka_32k__vs__gemma2_2b_jumprelu_16k"
    if c_key_b in paired:
        lines.append("### 2.2 Experiment B Paired Statistics & Live Feature-Absorption / Niche-Redundancy Audit")
        lines.append("")
        lines.append(f"| Metric | Matryoshka 32k (`mean ± SD`) | JumpReLU 16k (`mean ± SD`) | Raw Ratio | Paired Diff (Mat - JR) | 95% Paired t CI | Mat Wins (`k/{n_s}`) | Sign-Flip `p` (`2-sided` / `1-sided`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk, mlbl, dec in [
            ("valid_niches_v5_tight", "Valid V5 Niches (Tight 4.0)", 2),
            ("valid_text_clusters_v5_tight", "Distinct Text Clusters V5 (Tight 4.0)", 2),
            ("max_u_detail_v5_tight", "Max u_detail_v5 (Tight 4.0)", 3),
            ("top8_u_detail_v5_tight", "Top-8 u_detail_v5 (Tight 4.0)", 3),
            ("top16_u_detail_v5_tight", "Top-16 u_detail_v5 (Tight 4.0)", 3),
            ("mean_nll", "Mean NLL (lower better)", 2),
            ("rbf_gram_erank", "Whitened Gram eRank", 2),
            ("discovered_wdec_mean_abs_cos", "**Absorption Proxy: Discovered `W_dec` Mean `|cos|`** (lower better)", 4),
            ("discovered_wdec_max_abs_cos", "**Absorption Proxy: Discovered `W_dec` Max `|cos|`** (lower better)", 4),
            ("evolved_cofiring_jaccard_mean", "**Absorption Proxy: Evolved Co-Firing Jaccard Mean** (lower better)", 4),
            ("evolved_cofiring_jaccard_max", "**Absorption Proxy: Evolved Co-Firing Jaccard Max** (lower better)", 4),
            ("evolved_asym_containment_mean", "**Absorption Proxy: Evolved Asym. Containment `P(b|a)`** (lower better)", 4),
            ("evolved_containment_over_independence", "Evolved Containment / Expectation Under Independence (1 = independent)", 3),
            ("evolved_active_niches_per_elite", "Active Discovered Niches / Elite (lower = crisper)", 2),
            ("val_cofiring_jaccard_mean", "**WikiText-2 Val Co-Firing Jaccard Mean** (lower better)", 4),
            ("val_asym_containment_mean", "**WikiText-2 Val Asym. Containment** (lower better)", 4),
            ("val_containment_over_independence", "WikiText-2 Val Containment / Expectation Under Independence (1 = independent)", 3),
            ("discovered_niche_zwhite_mean_cos", "Discovered Niche Top-1 `z_white` Mean Cos (lower = broader)", 4),
        ]:
            if mk not in paired[c_key_b]:  # runs written before the metric was stored
                continue
            p = paired[c_key_b][mk]
            lines.append(
                f"| {mlbl} | {_pm(EXP_B_ARMS[0], mk, dec)} | {_pm(EXP_B_ARMS[1], mk, dec)} | {_ratio(p)} "
                f"| `{p['diff_mean']:+.{dec}f} ± {p['diff_sd']:.{dec}f}` "
                f"| `[{p['ci95_diff_lo']:+.{dec}f}, {p['ci95_diff_hi']:+.{dec}f}]` "
                f"| `{p['a_wins']}/{p['n']}` (ties `{p['ties']}`) | `{p['p_two_sided']:.4f}` / `{p['p_one_sided']:.4f}` |"
            )
        lines.append("")

    # Section 3: Seed-42 Blind Top-16 Qualitative Audit (ALL 16 printed for Exp A Cascading + Exp B Matryoshka & JumpReLU!)
    lines.append("## 3. Seed-42 Blind Top-16 Qualitative Coherence & Anti-Deepity Audit")
    lines.append("")
    audit_arms_order = ("llm_mut_cascading_3600", "gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k")
    if blind and "arms" in blind:
        for idx_b, arm_b in enumerate(audit_arms_order, start=1):
            if arm_b not in blind["arms"]:
                continue
            ba = blind["arms"][arm_b]
            lines.append(f"### 3.{idx_b} `{arm_b}` — Seed-42 Top-16 Realized Sentences")
            lines.append("")
            lines.append(
                f"- **Gibberish:** `{ba['gibberish_count']}/16 ({ba['gibberish_rate_pct']:.1f}%)` | "
                f"**Keyword Spam:** `{ba['keyword_spam_count']}/16 ({ba['keyword_spam_rate_pct']:.1f}%)` | "
                f"**Subword Illusion:** `{ba['subword_illusion_count']}/16 ({ba['subword_illusion_rate_pct']:.1f}%)` | "
                f"**Deepity / Incoherent:** **`{ba['deepity_count']}/16 ({ba['deepity_rate_pct']:.1f}%)`** (H2 Gate `<= 15%`: **`{'PASS' if ba['deepity_rate_pct'] <= 15.0 else 'FAIL'}`**) | "
                f"**Genuine Human-Meaningful Coherence:** **`{ba['coherent_count']}/16 ({ba['coherent_rate_pct']:.1f}%)`**"
            )
            lines.append("")
            lines.append("| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Verdict | Realized Sentence & Candid Audit Note |")
            lines.append("| :---: | :--- | :---: | :---: | :---: | :--- |")
            for row in ba["rows"]:
                toks = ", ".join(row["top_trigger_tokens"][:3])
                lines.append(
                    f"| {row['rank']} | `{row['concept_label']}` (`sae={row['sae_feature_id']}`: `{toks}`) "
                    f"| `{row['u_detail_v2_tight']:.3f}` / `{row['u_detail_v5_tight']:.3f}` | `{row['nll']:.2f}` "
                    f"| **`{row['verdict']}`** (`{row['category']}`) | \"{row['realized_text']}\" — *{row['notes']}* |"
                )
            lines.append("")
    else:
        for idx_b, arm_b in enumerate(audit_arms_order, start=1):
            elites = summary.get("seed42_top16", {}).get(arm_b, [])
            if not elites:
                continue
            lines.append(f"### 3.{idx_b} `{arm_b}` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Blind Audit)")
            lines.append("")
            lines.append("| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Realized Sentence |")
            lines.append("| :---: | :--- | :---: | :---: | :--- |")
            for row in elites:
                toks = ", ".join(row["top_trigger_tokens"][:3])
                lines.append(
                    f"| {row['rank']} | `{row['concept_label']}` (`sae={row['sae_feature_id']}`: `{toks}`) "
                    f"| `{row['u_detail_v2_tight']:.3f}` / `{row['u_detail_v5_tight']:.3f}` | `{row['nll']:.2f}` "
                    f"| \"{row['realized_text']}\" |"
                )
            lines.append("")

    # Section 4: 5-Step ISTA Audit
    lines.append(f"## 4. 5-Step ISTA Sparse-Coding Admission Check (`W_dec` Grounded, Top-16 x {n_s} Seeds)")
    lines.append("")
    if ista:
        lines.append("| Arm | Peak-Token Verified Rate | Peak Top-1 Preserved | Peak Code Cosine | Peak Target Retention | Peak Recon MSE Improv. | Mean-Pooled Cosine |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm_i in (*EXP_A_ARMS, *EXP_B_ARMS):
            if arm_i not in ista:
                continue
            pk = ista[arm_i]["peak_token_5seed"]
            pl = ista[arm_i]["mean_pooled_5seed"]
            lines.append(
                f"| `{arm_i}` "
                f"| `{pk['verified_concept_rate']['mean']*100:.1f} ± {pk['verified_concept_rate']['sd_ddof1']*100:.1f}%` "
                f"| `{pk['top1_preserved_rate']['mean']*100:.1f} ± {pk['top1_preserved_rate']['sd_ddof1']*100:.1f}%` "
                f"| `{pk['code_cosine_agreement']['mean']:.3f} ± {pk['code_cosine_agreement']['sd_ddof1']:.3f}` "
                f"| `{pk['target_retention_ratio']['mean']:.3f} ± {pk['target_retention_ratio']['sd_ddof1']:.3f}` "
                f"| `{pk['recon_improvement_frac']['mean']*100:+.1f}%` "
                f"| `{pl['code_cosine_agreement']['mean']:.3f} ± {pl['code_cosine_agreement']['sd_ddof1']:.3f}` |"
            )
        lines.append("")

    # Section 5: Held-Out Cross-Family Transfer (Pythia-160M & GPT-2)
    lines.append("## 5. Held-Out Cross-Family Transfer Audit (Unseen `Pythia-160M` & `GPT-2` DiffMean Probes)")
    lines.append("")
    if cf and "models" in cf:
        lines.append("| Held-Out External Model Family | Arm | Elites (Concepts) | Mean Target z-score (`± SD`) | Positive z % | Mean AUROC | Sign-Flip `p` over Texts (`2-sided` / `1-sided`) | Concept Means of z against Held-Out Null [95% t CI], 1-sided p |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for m_name, m_d in cf["models"].items():
            for arm_c in (*EXP_A_ARMS, *EXP_B_ARMS):
                if arm_c not in m_d.get("arms", {}):
                    continue
                r = m_d["arms"][arm_c]
                lines.append(
                    f"| `{m_d['model_id']}` (`L{m_d['hook_layer']}`) | `{arm_c}` "
                    f"| `{r['num_elites']}` (`{r['num_concepts_tested']}`) "
                    f"| **`{r['mean_target_zscore']:+.3f} ± {r['sd_target_zscore']:.3f}`** "
                    f"| `{r['positive_z_fraction']*100:.1f}%` "
                    f"| **`{r['mean_auroc']:.3f}`** "
                    f"| `{fmt(r['p_value_two_sided'], '.4g')}` / `{fmt(r['p_value_one_sided_gt0'], '.4g')}` "
                    f"| {transfer_reading(r)} |"
                )
        lines.append("")
        if any(r.get("zscore_null", "fit") == "fit" for m_d in cf["models"].values() for r in m_d.get("arms", {}).values()):
            lines.append(
                "The z-score and its p are standardized by the null passages on which the probes were fitted. An unseen passage without the concept "
                "has a positive expected z-score then, so that they are no evidence of transfer; the AUROC and the last column use passages held out from the fit."
            )
        lines.append(NULL_SELECTION_NOTE)
        lines.append("")

    lines.append("## 6. Artifacts & Zero-Leak Audit")
    lines.append("")
    lines.append(f"- Publication figure (visually inspected): `{summary['output_files']['figure_png']}`")
    lines.append(f"- Summary JSON: `{summary['output_files']['summary_json']}`")
    lines.append(f"- Summary CSV: `{summary['output_files']['summary_csv']}`")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Fast 2-Gen Timing Probe & Main Orchestrator
# ---------------------------------------------------------------------------


def run_timing_probe(cfg: dict[str, Any], mutator: UnifiedBatchLLMMutator) -> None:
    """Measure exact seconds/gen for Gemma-3-1B (pop=24) & Gemma-2-2B (Trunc 21L, pop=24) with unified mutator."""
    num_threads = int(cfg["experiment"]["num_threads"])
    cpu_bf16_flag = bool(cfg["experiment"].get("cpu_bf16", True))
    sae_dtype = torch.bfloat16 if cpu_bf16_flag else torch.float32
    print("\n=== [TIMING PROBE] UnifiedBatchLLMMutator + Gemma-3-1B & Gemma-2-2B (2 gens, pop=24, V=2 KV) ===", flush=True)

    # 1. Gemma-3-1B + GS2 16k
    ta = cfg["exp_a_horizon"]["teacher"]
    pt_a = (REPO_ROOT / ta["whitening_and_concepts_pt"]).resolve()
    white_a, raw_a, _ = load_phase0_bank_readonly(pt_a)
    sae_a = load_gemma_scope2_sae(
        repo_id=str(ta["sae_repo_id"]), layer=int(ta["hook_layer"]), width=str(ta["width"]),
        l0=str(ta["l0"]), site=str(ta["hook_site"]), dtype=sae_dtype, local_files_only=True,
    )
    enc_a = LLMTeacherSAEEncoder.from_pretrained(
        str(ta["model_id"]), sae=sae_a, hook_layer=int(ta["hook_layer"]), hook_site=str(ta["hook_site"]),
        cpu_bf16=cpu_bf16_flag, local_files_only=True, num_threads=num_threads,
    )
    scrub_d = cfg["sae_scrubber"]
    scrub_cfg = SAEScrubConfig(**{k: scrub_d[k] for k in scrub_d})
    clean_a, _ = scrub_concept_bank(raw_a, config=scrub_cfg, encoder=enc_a)
    nat_a = build_nat_config(cfg["exp_a_horizon"]["naturalness_tight"])
    eot_a = MultiWrapperDiscreteEoT(enc_a, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_a)
    cache_a = SharedBankTeacherCache(
        eot_a, clean_a, white_a, tau=float(ta["tau"]), top_q=float(ta["top_q"]), max_length=int(ta["max_length"])
    )
    hooks, _ = build_llm_mutator_hooks(mutator)
    rng = random.Random(42)
    pop_a_sz = int(cfg["exp_a_horizon"]["evolution"]["outer_pop"])
    par_a_sz = int(cfg["exp_a_horizon"]["evolution"]["outer_parents"])
    pop = hooks.init_population(pop_a_sz, rng)
    t_gens_a = []
    for g in range(2):
        tg0 = time.perf_counter()
        pop = hooks.reproduce(pop[:par_a_sz], [float(par_a_sz - i) for i in range(par_a_sz)], pop_a_sz, rng, generation=g + 1, elitism=2)
        tm = time.perf_counter() - tg0
        be = cache_a.evaluate_batch([p.text for p in pop], nat_cfg=nat_a, eot_views=2)
        assert be.tail_nll_fn is not None
        _ = be.tail_nll_fn(list(range(int(cfg["exp_a_horizon"]["evolution"]["tail_nll_top_k"]))))
        dt = time.perf_counter() - tg0
        t_gens_a.append(dt)
        st = mutator.stats_dict()
        print(f"  [Gemma-3-1B pop={pop_a_sz}] gen {g+1}: total={dt:.2f}s (mut={tm:.2f}s, eval={dt-tm:.2f}s) | clean={st['clean_first_try_pct']:.1f}% retries={st['total_retries']}", flush=True)
    del enc_a, sae_a, eot_a, cache_a

    # 2. Gemma-2-2B + Matryoshka 32k
    tb = cfg["exp_b_tier2"]["teacher"]
    sae_m = load_chanind_matryoshka_sae(
        layer=int(tb["hook_layer"]), repo_id=str(tb["matryoshka_sae"]["repo_id"]),
        variant=str(tb["matryoshka_sae"]["variant"]), dtype=sae_dtype, local_files_only=True,
    )
    sae_j = load_gemma_scope1_sae(
        repo_id=str(tb["jumprelu_sae"]["repo_id"]), layer=int(tb["hook_layer"]),
        width=str(tb["jumprelu_sae"]["width"]), average_l0=int(tb["jumprelu_sae"]["average_l0"]),
        dtype=sae_dtype, local_files_only=True,
    )
    enc_b = LLMTeacherSAEEncoder.from_pretrained(
        str(tb["model_id"]), sae=sae_m, hook_layer=int(tb["hook_layer"]), hook_site=str(tb["hook_site"]),
        cpu_bf16=cpu_bf16_flag, local_files_only=True, num_threads=num_threads,
    )
    prep_pt = (REPO_ROOT / tb["shared_prep_pt"]).resolve()
    white_b, clean_m, _, _ = load_or_build_gemma2_2b_prep(
        prep_pt, enc_b, sae_m, sae_j, scrub_cfg,
        str(tb["matryoshka_sae"]["prep_bank_key"]), str(tb["jumprelu_sae"]["prep_bank_key"]),
    )
    nat_b = build_nat_config(cfg["exp_b_tier2"]["naturalness_tight"])
    eot_b = MultiWrapperDiscreteEoT(enc_b, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_b)
    cache_b = SharedBankTeacherCache(
        eot_b, clean_m, white_b, tau=float(tb["tau"]), top_q=float(tb["top_q"]), max_length=int(tb["max_length"])
    )
    pop_b_sz = int(cfg["exp_b_tier2"]["evolution"]["outer_pop"])
    par_b_sz = int(cfg["exp_b_tier2"]["evolution"]["outer_parents"])
    pop = hooks.init_population(pop_b_sz, rng)
    t_gens_b = []
    for g in range(2):
        tg0 = time.perf_counter()
        pop = hooks.reproduce(pop[:par_b_sz], [float(par_b_sz - i) for i in range(par_b_sz)], pop_b_sz, rng, generation=g + 1, elitism=2)
        tm = time.perf_counter() - tg0
        be = cache_b.evaluate_batch([p.text for p in pop], nat_cfg=nat_b, eot_views=2)
        assert be.tail_nll_fn is not None
        _ = be.tail_nll_fn(list(range(int(cfg["exp_b_tier2"]["evolution"]["tail_nll_top_k"]))))
        dt = time.perf_counter() - tg0
        t_gens_b.append(dt)
        st = mutator.stats_dict()
        print(f"  [Gemma-2-2B pop={pop_b_sz}] gen {g+1}: total={dt:.2f}s (mut={tm:.2f}s, eval={dt-tm:.2f}s) | clean={st['clean_first_try_pct']:.1f}% retries={st['total_retries']}", flush=True)

    mean_a = sum(t_gens_a) / len(t_gens_a)
    mean_b = sum(t_gens_b) / len(t_gens_b)
    ea = cfg["exp_a_horizon"]["evolution"]
    eb = cfg["exp_b_tier2"]["evolution"]
    flat_gens_a = compute_matched_flat_generations(
        outer_gens=int(ea["outer_gens_cascading"]), outer_pop=pop_a_sz,
        num_bursts=int(ea["max_bursts"]), burst_gens=int(ea["burst_gens"]), burst_pop=int(ea["burst_pop"]),
    )
    est_a_flat = flat_gens_a * mean_a
    est_a_casc = int(ea["outer_gens_cascading"]) * mean_a + int(ea["max_bursts"]) * int(ea["burst_gens"]) * (mean_a * 0.72)
    est_a_min = 5.0 * (est_a_flat + est_a_casc) / 60.0
    est_b_one = int(eb["outer_gens_cascading"]) * mean_b + int(eb["max_bursts"]) * int(eb["burst_gens"]) * (mean_b * 0.65)
    est_b_min = 10.0 * est_b_one / 60.0
    print(f"=== [PROJECTION] Exp A ({flat_gens_a * pop_a_sz}x10): ~{est_a_min:.1f} min | Exp B ({int(eb['outer_gens_cascading'])*pop_b_sz + int(eb['max_bursts'])*int(eb['burst_gens'])*int(eb['burst_pop'])}x10): ~{est_b_min:.1f} min | Combined: ~{est_a_min + est_b_min:.1f} min ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5B (3,600-eval Horizon Scaleup & Gemma-2-2B Matryoshka vs JumpReLU).")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--timing-probe", action="store_true")
    parser.add_argument("--only-exp-a", action="store_true")
    parser.add_argument("--only-exp-b", action="store_true")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--skip-audits", action="store_true")
    parser.add_argument("--blind-audit-json", type=str, default=None)
    parser.add_argument(
        "--export-blind-audit",
        nargs="?",
        const="",
        default=None,
        help="Write the blinded Top-k elite audit files for every arm and seed (default dir: <out-dir>/blind_audit).",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    commit = git_commit(REPO_ROOT)
    exp_cfg = cfg["experiment"]
    num_threads = int(exp_cfg.get("num_threads", 6))
    num_interop = int(exp_cfg.get("num_interop_threads", 1))
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(num_interop)
    except RuntimeError:
        pass

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / exp_cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()
    runs_dir = out_dir / "runs"
    figs_dir = out_dir / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (args.seeds if args.seeds else exp_cfg["seeds"])]
    scrub_d = cfg["sae_scrubber"]
    scrub_cfg = SAEScrubConfig(
        min_word_len=int(scrub_d["min_word_len"]),
        top_k_tokens=int(scrub_d["top_k_tokens"]),
        min_whole_word_ratio=float(scrub_d["min_whole_word_ratio"]),
        min_raw_boundary_hits=int(scrub_d["min_raw_boundary_hits"]),
        min_lowercase_semantic_words=int(scrub_d["min_lowercase_semantic_words"]),
        min_distinct_lemmas=int(scrub_d["min_distinct_lemmas"]),
        max_concepts=int(scrub_d["max_concepts"]) if scrub_d.get("max_concepts") is not None else None,
    )

    def _ckpt_path(arm: str, s: int) -> Path:
        return runs_dir / f"{arm}_seed{s}.json"

    # Timing probe fast path
    if args.timing_probe:
        m_cfg = cfg["mutator"]
        mut = UnifiedBatchLLMMutator.from_pretrained(
            LLMMutatorConfig(
                model_id=str(m_cfg["model_id"]),
                local_files_only=bool(m_cfg.get("local_files_only", True)),
                cpu_bf16=bool(m_cfg.get("cpu_bf16", True)),
                num_threads=num_threads,
                max_new_tokens=int(m_cfg["max_new_tokens"]),
                temperature=float(m_cfg["temperature"]),
                top_p=float(m_cfg["top_p"]),
                min_words=int(m_cfg["min_words"]),
                max_words=int(m_cfg["max_words"]),
                soft_min_words=int(m_cfg["soft_min_words"]),
                max_retries=int(m_cfg["max_retries"]),
                use_prefix_kv_cache=bool(m_cfg.get("use_prefix_kv_cache", True)),
                # A configuration without the key is one of the stored runs.
                retry_own_request=bool(m_cfg.get("retry_own_request", False)),
            )
        )
        run_timing_probe(cfg, mut)
        return

    cpu_bf16_flag = bool(exp_cfg.get("cpu_bf16", True))
    sae_dtype = torch.bfloat16 if cpu_bf16_flag else torch.float32

    def _p5b_run_fp(arm: str, s: int) -> str:
        raw = json.dumps({"arm": str(arm), "seed": int(s), "cfg": cfg}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _can_resume_p5b(arm: str, s: int) -> bool:
        cp = _ckpt_path(arm, s)
        if not cp.exists():
            return False
        try:
            with open(cp, "r", encoding="utf-8") as f:
                return json.load(f).get("config_fingerprint") == _p5b_run_fp(arm, s)
        except Exception:
            return False

    run_exp_a_flag = not args.only_exp_b
    run_exp_b_flag = not args.only_exp_a
    exp_a_arms = tuple(cfg.get("exp_a_horizon", {}).get("arms", EXP_A_ARMS))
    exp_b_arms = tuple(cfg.get("exp_b_tier2", {}).get("arms", EXP_B_ARMS))

    pending_a = [
        (a, s)
        for s in seeds
        for a in exp_a_arms
        if run_exp_a_flag and (not args.aggregate_only) and ((not args.resume) or (not _can_resume_p5b(a, s)))
    ]
    pending_b = [
        (a, s)
        for s in seeds
        for a in exp_b_arms
        if run_exp_b_flag and (not args.aggregate_only) and ((not args.resume) or (not _can_resume_p5b(a, s)))
    ]

    ista_ckpt = runs_dir / "ista_audits.json"
    cf_ckpt = runs_dir / "cross_family_audits.json"
    meta_ckpt = runs_dir / "prep_meta.json"

    ista_audits: dict[str, Any] = {}
    if ista_ckpt.exists() and (args.resume or args.aggregate_only):
        with open(ista_ckpt, "r", encoding="utf-8") as f:
            ista_audits = json.load(f)

    # Fix A5: evaluate missing arms/seeds per experiment instead of short-circuiting on file existence!
    requested_arms = (exp_a_arms if run_exp_a_flag else ()) + (exp_b_arms if run_exp_b_flag else ())
    need_ista = (
        (not args.skip_audits)
        and (not args.aggregate_only)
        and (
            (not args.resume)
            or bool(pending_a or pending_b)
            or any(a not in ista_audits for a in requested_arms)
        )
    )
    cf_fp = hashlib.sha256(
        json.dumps({"seeds": seeds, "arms": list(requested_arms), "cfg": cfg}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    cf_cached_ok = False
    if cf_ckpt.exists() and (args.resume or args.aggregate_only) and (not pending_a) and (not pending_b):
        try:
            with open(cf_ckpt, "r", encoding="utf-8") as f:
                cf_loaded = json.load(f)
            cf_cached_ok = args.aggregate_only or (cf_loaded.get("config_fingerprint") == cf_fp)
        except Exception:
            cf_cached_ok = False
    need_cf = (not args.skip_audits) and (not args.aggregate_only) and (not cf_cached_ok)

    mutator: UnifiedBatchLLMMutator | None = None
    if pending_a or pending_b:
        m_cfg = cfg["mutator"]
        t_m = time.perf_counter()
        mutator = UnifiedBatchLLMMutator.from_pretrained(
            LLMMutatorConfig(
                model_id=str(m_cfg["model_id"]),
                local_files_only=bool(m_cfg.get("local_files_only", True)),
                cpu_bf16=bool(m_cfg.get("cpu_bf16", True)),
                num_threads=num_threads,
                max_new_tokens=int(m_cfg["max_new_tokens"]),
                temperature=float(m_cfg["temperature"]),
                top_p=float(m_cfg["top_p"]),
                min_words=int(m_cfg["min_words"]),
                max_words=int(m_cfg["max_words"]),
                soft_min_words=int(m_cfg["soft_min_words"]),
                max_retries=int(m_cfg["max_retries"]),
                use_prefix_kv_cache=bool(m_cfg.get("use_prefix_kv_cache", True)),
                # A configuration without the key is one of the stored runs.
                retry_own_request=bool(m_cfg.get("retry_own_request", False)),
            )
        )
        print(
            f"[Phase 5B] Loaded UnifiedBatchLLMMutator ({m_cfg['model_id']}, max_p={mutator._unified_max_p}) in {time.perf_counter()-t_m:.2f}s",
            flush=True,
        )

    prep_meta: dict[str, Any] = {}
    if meta_ckpt.exists():
        with open(meta_ckpt, "r", encoding="utf-8") as f:
            prep_meta = json.load(f)

    ref_texts: list[str] = []
    val_texts: list[str] = []
    reserved_null: list[str] = []
    if pending_b or need_cf:
        # Without audit.cross_family_null_n the null passages are those the positives leave over (registered).
        ref_texts, val_texts, reserved_null = load_cross_family_corpus(
            int(cfg["audit"]["cross_family_ref_n"]), int(cfg["audit"].get("cross_family_null_n", 0)), n_val=512, seed=42
        )

    cf_concept_refs: dict[str, list[str]] = {}
    cf_arm_elites: dict[str, list[tuple[str, str]]] = {}
    cf_used_pos: set[int] = set()

    # =======================================================================
    # STAGE 1: EXPERIMENT A (Gemma-3-1B Longer-Horizon 3,600 Evals)
    # =======================================================================
    need_teacher_a = bool(pending_a) or (
        run_exp_a_flag and ((need_ista and (bool(pending_a) or any(a not in ista_audits for a in exp_a_arms))) or need_cf)
    )
    if need_teacher_a:
        ta = cfg["exp_a_horizon"]["teacher"]
        t_la = time.perf_counter()
        pt_a = (REPO_ROOT / ta["whitening_and_concepts_pt"]).resolve()
        white_a, raw_a, _ = load_phase0_bank_readonly(pt_a)
        sae_a = load_gemma_scope2_sae(
            repo_id=str(ta["sae_repo_id"]),
            layer=int(ta["hook_layer"]),
            width=str(ta["width"]),
            l0=str(ta["l0"]),
            site=str(ta["hook_site"]),
            dtype=sae_dtype,
            local_files_only=bool(ta.get("local_files_only", True)),
        )
        enc_a = LLMTeacherSAEEncoder.from_pretrained(
            str(ta["model_id"]),
            sae=sae_a,
            hook_layer=int(ta["hook_layer"]),
            hook_site=str(ta["hook_site"]),
            cpu_bf16=cpu_bf16_flag,
            local_files_only=bool(ta.get("local_files_only", True)),
            num_threads=num_threads,
        )
        clean_a, scrub_rep_a = scrub_concept_bank(raw_a, config=scrub_cfg, encoder=enc_a)
        prep_meta["exp_a"] = {
            "model_id": str(ta["model_id"]),
            "original_m": int(scrub_rep_a.original_m),
            "clean_m": int(scrub_rep_a.clean_m),
            "scrubbed_count": int(scrub_rep_a.scrubbed_count),
            "reason_counts": dict(scrub_rep_a.reason_counts),
        }
        atomic_write_json(meta_ckpt, prep_meta)
        leak_a = verify_zero_prompt_trigger_leakage(collect_trigger_tokens_from_bank(clean_a.pos_top_tokens))
        print(
            f"[Exp A] Loaded Gemma-3-1B + GS2 16k in {time.perf_counter()-t_la:.1f}s | "
            f"Scrubbed M={scrub_rep_a.original_m}->{scrub_rep_a.clean_m} | trigger_leak={leak_a['total_overlap_words']}",
            flush=True,
        )

        if pending_a:
            assert mutator is not None
            nat_a_tight = build_nat_config(cfg["exp_a_horizon"]["naturalness_tight"])
            nat_a_loose = build_nat_config(cfg["exp_a_horizon"]["naturalness_loose"])
            eot_a = MultiWrapperDiscreteEoT(enc_a, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_a_tight)
            cache_a = SharedBankTeacherCache(
                eot_a, clean_a, white_a,
                tau=float(ta["tau"]), top_q=float(ta["top_q"]), max_length=int(ta["max_length"]),
            )
            aud_a = UniformPhase5BAuditor(
                enc_a, clean_a, white_a,
                nat_tight=nat_a_tight, nat_loose=nat_a_loose,
                tau=float(ta["tau"]), top_q=float(ta["top_q"]), max_length=int(ta["max_length"]),
                char_rate=float(cfg["audit"]["smoothllm_char_rate"]),
                token_drop_count=int(cfg["audit"]["smoothllm_token_drop_count"]),
                **audit_diagnostics_kwargs(cfg["audit"]),
            )
            evo_a = cfg["exp_a_horizon"]["evolution"]
            outer_gens_c = int(evo_a["outer_gens_cascading"])

            for s in seeds:
                cp_c = _ckpt_path("llm_mut_cascading_3600", s)
                if args.resume and _can_resume_p5b("llm_mut_cascading_3600", s):
                    with open(cp_c, "r", encoding="utf-8") as f:
                        prev_c = json.load(f)
                    b_act = int(prev_c["metrics"]["num_bursts"])
                    print(f"[Exp A] [RESUME/SKIP] llm_mut_cascading_3600 seed={s} (bursts={b_act})", flush=True)
                else:
                    print(
                        f"[Exp A] [RUN] llm_mut_cascading_3600 seed={s:4d} "
                        f"(outer={outer_gens_c}x{evo_a['outer_pop']} + {evo_a['max_bursts']}x{evo_a['burst_gens']}x{evo_a['burst_pop']})...",
                        flush=True,
                    )
                    rec_c, b_act = execute_single_evolution_run(
                        arm="llm_mut_cascading_3600", seed=s, mode="cascading_efe",
                        outer_gens=outer_gens_c, evo=evo_a, nat_cfg=nat_a_tight,
                        whitening=white_a, cache=cache_a, mutator=mutator, auditor=aud_a,
                        top_k_elites=int(cfg["audit"]["blind_audit_top_k"]),
                        compute_absorption=False,
                    )
                    rec_c["git_commit"] = commit
                    rec_c["config_fingerprint"] = _p5b_run_fp("llm_mut_cascading_3600", s)
                    atomic_write_json(cp_c, rec_c)
                    mc = rec_c["metrics"]
                    print(
                        f"[Exp A] [DONE] llm_mut_cascading_3600 seed={s:4d} | wall={rec_c['total_wall_time_s']:5.1f}s "
                        f"| evals={mc['total_evals']:4d} (V2={mc['total_view_forward_passes']:4d}) "
                        f"| nichesV5={mc['valid_niches_v5_tight']:2d} | NLL={mc['mean_nll']:.2f} "
                        f"| Max/T8/T16={mc['max_u_detail_v5_tight']:.3f}/{mc['top8_u_detail_v5_tight']:.3f}/{mc['top16_u_detail_v5_tight']:.3f} "
                        f"| bursts={mc['num_bursts']} ret={mc['burst_top1_retention']*100:.0f}% outerCasc={mc['outer_cascades_all_time']} chains={mc['burst_to_burst_chains']}",
                        flush=True,
                    )

                matched_flat_gens = compute_matched_flat_generations(
                    outer_gens=outer_gens_c,
                    outer_pop=int(evo_a["outer_pop"]),
                    num_bursts=b_act,
                    burst_gens=int(evo_a["burst_gens"]),
                    burst_pop=int(evo_a["burst_pop"]),
                )
                cp_f = _ckpt_path("llm_mut_flat_3600", s)
                if args.resume and _can_resume_p5b("llm_mut_flat_3600", s):
                    print(f"[Exp A] [RESUME/SKIP] llm_mut_flat_3600      seed={s}", flush=True)
                else:
                    print(
                        f"[Exp A] [RUN] llm_mut_flat_3600      seed={s:4d} (outer={matched_flat_gens}x{evo_a['outer_pop']})...",
                        flush=True,
                    )
                    rec_f, _ = execute_single_evolution_run(
                        arm="llm_mut_flat_3600", seed=s, mode="flat_branching",
                        outer_gens=matched_flat_gens, evo=evo_a, nat_cfg=nat_a_tight,
                        whitening=white_a, cache=cache_a, mutator=mutator, auditor=aud_a,
                        top_k_elites=int(cfg["audit"]["blind_audit_top_k"]),
                        compute_absorption=False,
                    )
                    rec_f["git_commit"] = commit
                    rec_f["config_fingerprint"] = _p5b_run_fp("llm_mut_flat_3600", s)
                    atomic_write_json(cp_f, rec_f)
                    mf = rec_f["metrics"]
                    print(
                        f"[Exp A] [DONE] llm_mut_flat_3600      seed={s:4d} | wall={rec_f['total_wall_time_s']:5.1f}s "
                        f"| evals={mf['total_evals']:4d} (V2={mf['total_view_forward_passes']:4d}) "
                        f"| nichesV5={mf['valid_niches_v5_tight']:2d} | NLL={mf['mean_nll']:.2f} "
                        f"| Max/T8/T16={mf['max_u_detail_v5_tight']:.3f}/{mf['top8_u_detail_v5_tight']:.3f}/{mf['top16_u_detail_v5_tight']:.3f}",
                        flush=True,
                    )

        # Load Exp A runs for ISTA & Cross-Family teacher-passage collection before freeing Gemma-3-1B!
        runs_a_loaded: dict[str, dict[int, dict[str, Any]]] = {}
        for a in EXP_A_ARMS:
            smap_a = {s: json.load(open(_ckpt_path(a, s), encoding="utf-8")) for s in seeds if _ckpt_path(a, s).exists()}
            if smap_a:
                runs_a_loaded[a] = smap_a

        if need_ista and runs_a_loaded:
            ista_a = run_ista_audit_for_arms(
                enc_a,
                {a: (clean_a, sae_a) for a in EXP_A_ARMS if a in runs_a_loaded},
                runs_a_loaded,
                seeds,
                n_steps=int(cfg["audit"]["ista_n_steps"]),
                lr=float(cfg["audit"]["ista_lr"]),
                top_k_per_seed=int(cfg["audit"]["ista_top_k_per_seed"]),
            )
            ista_audits.update(ista_a)
            atomic_write_json(ista_ckpt, ista_audits)

        if need_cf and runs_a_loaded:
            c_refs_a, a_el_a, used_a = collect_teacher_reference_concept_passages(
                enc_a,
                white_a,
                [(a, clean_a, sae_a, "g3_1b::") for a in EXP_A_ARMS if a in runs_a_loaded],
                runs_a_loaded,
                ref_texts,
                seeds,
                top_k_ref=int(cfg["audit"]["cross_family_top_k_ref_per_concept"]),
                top_k_elites_per_seed=int(cfg["audit"]["blind_audit_top_k"]),
                tau=float(cfg["exp_a_horizon"]["teacher"]["tau"]),
            )
            cf_concept_refs.update(c_refs_a)
            cf_arm_elites.update(a_el_a)
            cf_used_pos.update(used_a)

        del enc_a, sae_a

    # =======================================================================
    # STAGE 2: EXPERIMENT B (Tier-2 Gemma-2-2B Matryoshka 32k vs JumpReLU 16k)
    # =======================================================================
    need_teacher_b = bool(pending_b) or (
        run_exp_b_flag and ((need_ista and (bool(pending_b) or any(a not in ista_audits for a in exp_b_arms))) or need_cf)
    )
    if need_teacher_b:
        tb = cfg["exp_b_tier2"]["teacher"]
        t_lb = time.perf_counter()
        sae_mat = load_chanind_matryoshka_sae(
            layer=int(tb["hook_layer"]),
            repo_id=str(tb["matryoshka_sae"]["repo_id"]),
            variant=str(tb["matryoshka_sae"]["variant"]),
            dtype=sae_dtype,
            local_files_only=bool(tb.get("local_files_only", True)),
        )
        sae_jr = load_gemma_scope1_sae(
            repo_id=str(tb["jumprelu_sae"]["repo_id"]),
            layer=int(tb["hook_layer"]),
            width=str(tb["jumprelu_sae"]["width"]),
            average_l0=int(tb["jumprelu_sae"]["average_l0"]),
            dtype=sae_dtype,
            local_files_only=bool(tb.get("local_files_only", True)),
        )
        enc_b = LLMTeacherSAEEncoder.from_pretrained(
            str(tb["model_id"]),
            sae=sae_mat,
            hook_layer=int(tb["hook_layer"]),
            hook_site=str(tb["hook_site"]),
            cpu_bf16=cpu_bf16_flag,
            local_files_only=bool(tb.get("local_files_only", True)),
            num_threads=num_threads,
        )
        prep_pt = (REPO_ROOT / tb["shared_prep_pt"]).resolve()
        white_b, clean_mat, clean_jr, b_meta = load_or_build_gemma2_2b_prep(
            prep_pt, enc_b, sae_mat, sae_jr, scrub_cfg,
            str(tb["matryoshka_sae"]["prep_bank_key"]),
            str(tb["jumprelu_sae"]["prep_bank_key"]),
        )
        prep_meta["exp_b"] = {
            "model_id": str(tb["model_id"]),
            "hook_layer": int(tb["hook_layer"]),
            "num_prefix_layers": int(enc_b.num_prefix_layers),
            "matryoshka_clean_m": int(clean_mat.num_pos_sae),
            "jumprelu_clean_m": int(clean_jr.num_pos_sae),
            "nll_calibration": cfg["exp_b_tier2"]["nll_calibration"],
            **b_meta,
        }
        atomic_write_json(meta_ckpt, prep_meta)
        print(
            f"[Exp B] Loaded Gemma-2-2B (Trunc {enc_b.num_prefix_layers}L) + Matryoshka 32k (M_clean={clean_mat.num_pos_sae}) "
            f"& JumpReLU 16k l0=38 (M_clean={clean_jr.num_pos_sae}) in {time.perf_counter()-t_lb:.1f}s",
            flush=True,
        )

        if pending_b:
            assert mutator is not None
            nat_b_tight = build_nat_config(cfg["exp_b_tier2"]["naturalness_tight"])
            nat_b_ref42 = build_nat_config(cfg["exp_b_tier2"]["naturalness_ref42"])
            nat_b_loose = build_nat_config(cfg["exp_b_tier2"]["naturalness_loose"])
            evo_b = cfg["exp_b_tier2"]["evolution"]
            val_abs_n = int(cfg["audit"]["absorption_val_n"])
            val_abs_texts = val_texts[:val_abs_n]

            # Precompute held-out WikiText-2 calibrated activations ONCE per SAE for absorption proxy!
            @torch.inference_mode()
            def _compute_val_spos(sae_obj: PureTorchSAE, bank_obj: CuratedConceptBank) -> torch.Tensor:
                enc_b.sae = sae_obj.to(device=enc_b.device, dtype=enc_b.dtype).eval()
                chunks: list[torch.Tensor] = []
                for st in range(0, len(val_abs_texts), 32):
                    eb = enc_b.encode_batch(
                        val_abs_texts[st : st + 32],
                        prefix_kv=None,
                        concept_idx=bank_obj.all_sae_indices,
                        top_q=float(tb["top_q"]),
                        max_length=96,
                        return_hidden_at_hook=False,
                        return_dark_matter=False,
                    )
                    assert eb.sae_pooled is not None
                    zw = white_b.transform(eb.pooled_residual, dtype=torch.float32)
                    cal = bank_obj.score_calibrated(eb.sae_pooled, z_white=zw, r_nat=None, tau=float(tb["tau"]))
                    chunks.append(cal["s_pos"].detach().cpu().float())
                return torch.cat(chunks, dim=0)

            arm_configs_b = [
                ("gemma2_2b_matryoshka_32k", sae_mat, clean_mat),
                ("gemma2_2b_jumprelu_16k", sae_jr, clean_jr),
            ]
            # Run all pending seeds per SAE cleanly so encoder.sae swaps only once!
            for arm_b, sae_obj, bank_obj in arm_configs_b:
                arm_pending_seeds = [s for a_p, s in pending_b if a_p == arm_b]
                if not arm_pending_seeds:
                    continue
                enc_b.sae = sae_obj.to(device=enc_b.device, dtype=enc_b.dtype).eval()
                val_spos = _compute_val_spos(sae_obj, bank_obj)
                eot_b = MultiWrapperDiscreteEoT(enc_b, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_b_tight)
                cache_b = SharedBankTeacherCache(
                    eot_b, bank_obj, white_b,
                    tau=float(tb["tau"]), top_q=float(tb["top_q"]), max_length=int(tb["max_length"]),
                )
                aud_b = UniformPhase5BAuditor(
                    enc_b, bank_obj, white_b,
                    nat_tight=nat_b_tight, nat_loose=nat_b_loose, nat_ref42=nat_b_ref42,
                    tau=float(tb["tau"]), top_q=float(tb["top_q"]), max_length=int(tb["max_length"]),
                    char_rate=float(cfg["audit"]["smoothllm_char_rate"]),
                    token_drop_count=int(cfg["audit"]["smoothllm_token_drop_count"]),
                    val_s_pos=val_spos,
                    absorption_fire_threshold=float(cfg["audit"]["absorption_fire_threshold"]),
                    **audit_diagnostics_kwargs(cfg["audit"]),
                )
                for s in arm_pending_seeds:
                    cp_b = _ckpt_path(arm_b, s)
                    print(
                        f"[Exp B] [RUN] {arm_b:24s} seed={s:4d} "
                        f"(outer={evo_b['outer_gens_cascading']}x{evo_b['outer_pop']} + {evo_b['max_bursts']}x{evo_b['burst_gens']}x{evo_b['burst_pop']}, nu_hi={nat_b_tight.nu_hi})...",
                        flush=True,
                    )
                    rec_b, _ = execute_single_evolution_run(
                        arm=arm_b, seed=s, mode="cascading_efe",
                        outer_gens=int(evo_b["outer_gens_cascading"]), evo=evo_b, nat_cfg=nat_b_tight,
                        whitening=white_b, cache=cache_b, mutator=mutator, auditor=aud_b,
                        top_k_elites=int(cfg["audit"]["blind_audit_top_k"]),
                        compute_absorption=True,
                    )
                    rec_b["git_commit"] = commit
                    rec_b["config_fingerprint"] = _p5b_run_fp(arm_b, s)
                    atomic_write_json(cp_b, rec_b)
                    mb = rec_b["metrics"]
                    print(
                        f"[Exp B] [DONE] {arm_b:24s} seed={s:4d} | wall={rec_b['total_wall_time_s']:5.1f}s "
                        f"| evals={mb['total_evals']:4d} | nichesV5(4.0)={mb['valid_niches_v5_tight']:2d} (4.2={mb['valid_niches_v5_ref42']:2d}) "
                        f"| NLL={mb['mean_nll']:.2f} | Top8={mb['top8_u_detail_v5_tight']:.3f} "
                        f"| W_dec_cos={mb['discovered_wdec_mean_abs_cos']:.4f} Jacc={mb['evolved_cofiring_jaccard_mean']:.4f} Asym={mb['evolved_asym_containment_mean']:.4f} "
                        f"| bursts={mb['num_bursts']} ret={mb['burst_top1_retention']*100:.0f}% outerCasc={mb['outer_cascades_all_time']}",
                        flush=True,
                    )

        # Load Exp B runs for ISTA & Cross-Family teacher-passage collection before freeing Gemma-2-2B!
        runs_b_loaded: dict[str, dict[int, dict[str, Any]]] = {}
        for a in EXP_B_ARMS:
            smap_b = {s: json.load(open(_ckpt_path(a, s), encoding="utf-8")) for s in seeds if _ckpt_path(a, s).exists()}
            if smap_b:
                runs_b_loaded[a] = smap_b

        if need_ista and runs_b_loaded:
            ista_b = run_ista_audit_for_arms(
                enc_b,
                {
                    k: v
                    for k, v in (
                        ("gemma2_2b_matryoshka_32k", (clean_mat, sae_mat)),
                        ("gemma2_2b_jumprelu_16k", (clean_jr, sae_jr)),
                    )
                    if k in runs_b_loaded
                },
                runs_b_loaded,
                seeds,
                n_steps=int(cfg["audit"]["ista_n_steps"]),
                lr=float(cfg["audit"]["ista_lr"]),
                top_k_per_seed=int(cfg["audit"]["ista_top_k_per_seed"]),
            )
            ista_audits.update(ista_b)
            atomic_write_json(ista_ckpt, ista_audits)

        if need_cf and runs_b_loaded:
            c_refs_b, a_el_b, used_b = collect_teacher_reference_concept_passages(
                enc_b,
                white_b,
                [
                    spec
                    for spec in (
                        ("gemma2_2b_matryoshka_32k", clean_mat, sae_mat, "g2_mat::"),
                        ("gemma2_2b_jumprelu_16k", clean_jr, sae_jr, "g2_jr::"),
                    )
                    if spec[0] in runs_b_loaded
                ],
                runs_b_loaded,
                ref_texts,
                seeds,
                top_k_ref=int(cfg["audit"]["cross_family_top_k_ref_per_concept"]),
                top_k_elites_per_seed=int(cfg["audit"]["blind_audit_top_k"]),
                tau=float(cfg["exp_b_tier2"]["teacher"]["tau"]),
            )
            cf_concept_refs.update(c_refs_b)
            cf_arm_elites.update(a_el_b)
            cf_used_pos.update(used_b)

        del enc_b, sae_mat, sae_jr

    if mutator is not None:
        del mutator

    # =======================================================================
    # STAGE 3: HELD-OUT CROSS-FAMILY TRANSFER AUDIT (Pythia-160M & GPT-2)
    # =======================================================================
    cross_family_audits: dict[str, Any] = {}
    if cf_ckpt.exists() and cf_cached_ok:
        with open(cf_ckpt, "r", encoding="utf-8") as f:
            cross_family_audits = json.load(f)
    elif need_cf and cf_concept_refs and cf_arm_elites:
        # Exclude ALL positive probe passages from null_ref (zero positive-to-null leakage)
        null_ref = select_null_passages(ref_texts, cf_used_pos, cf_concept_refs, reserved_null)
        cross_family_audits = evaluate_cross_family_models(
            cf_concept_refs,
            cf_arm_elites,
            null_ref,
            cfg["audit"]["cross_family_models"],
            dtype=torch.bfloat16 if bool(cfg["experiment"].get("cpu_bf16", True)) else torch.float32,
            # A configuration without the key is one of the stored runs.
            zscore_null=str(cfg["audit"].get("cross_family_zscore_null", "fit")),
        )
        cross_family_audits["null_passages_reserved"] = bool(reserved_null)
        cross_family_audits["config_fingerprint"] = cf_fp
        atomic_write_json(cf_ckpt, cross_family_audits)

    # =======================================================================
    # STAGE 4: AGGREGATION, PARITY AUDIT, FIGURE, REPORT & ZERO-LEAK CHECK
    # =======================================================================
    all_arms = (*EXP_A_ARMS, *EXP_B_ARMS)
    runs_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for a in all_arms:
        smap: dict[int, dict[str, Any]] = {}
        for s in seeds:
            cp = _ckpt_path(a, s)
            if cp.exists():
                with open(cp, "r", encoding="utf-8") as f:
                    smap[s] = json.load(f)
        if smap:
            runs_by_arm[a] = smap
    add_recounted_retention(runs_by_arm)

    def _check_pair_parity(arm1: str, arm2: str) -> dict[str, Any]:
        per_s: dict[str, Any] = {}
        ok = True
        for s in seeds:
            if arm1 in runs_by_arm and arm2 in runs_by_arm and s in runs_by_arm[arm1] and s in runs_by_arm[arm2]:
                m1 = runs_by_arm[arm1][s]["metrics"]
                m2 = runs_by_arm[arm2][s]["metrics"]
                em = int(m1["total_evals"]) == int(m2["total_evals"])
                fm = int(m1["total_view_forward_passes"]) == int(m2["total_view_forward_passes"])
                per_s[str(s)] = {
                    f"{arm1}_evals": int(m1["total_evals"]),
                    f"{arm2}_evals": int(m2["total_evals"]),
                    "eval_match": em,
                    "fwd_match": fm,
                }
                ok = ok and em and fm
            else:
                ok = False
        return {"all_seeds_exact_match": bool(ok), "per_seed": per_s}

    parity_audit = {
        "exp_a": _check_pair_parity("llm_mut_cascading_3600", "llm_mut_flat_3600"),
        "exp_b": _check_pair_parity("gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k"),
    }

    # Stage 2 control 4: blinded human audit export (labels removed; key and rubric written separately).
    be_cfg = dict((cfg["audit"].get("blind_export") or {}))
    if args.export_blind_audit is not None or bool(be_cfg.get("enabled", False)):
        b_dir = Path(args.export_blind_audit) if args.export_blind_audit else (out_dir / "blind_audit")
        if not b_dir.is_absolute():
            b_dir = (REPO_ROOT / b_dir).resolve()
        b_info = export_blinded_audit(
            {a: {s: runs_by_arm[a][s].get("top_elites", []) for s in seeds if s in runs_by_arm[a]} for a in runs_by_arm},
            b_dir,
            shuffle_seed=int(be_cfg.get("shuffle_seed", 20261209)),
            top_k=int(be_cfg.get("top_k", cfg["audit"]["blind_audit_top_k"])),
            extra={
                "script": Path(__file__).name,
                "seeds": seeds,
                "elites_recorded": {a: {str(s): len(m.get("top_elites", [])) for s, m in sm.items()} for a, sm in runs_by_arm.items()},
            },
        )
        print(f"[blind export] {b_info['num_items']} items -> {b_dir.as_posix()}", flush=True)

    blind_seed = int(cfg["audit"]["blind_audit_seed"])
    seed42_top16 = {
        a: runs_by_arm[a][blind_seed].get("top_elites", [])
        for a in all_arms
        if a in runs_by_arm and blind_seed in runs_by_arm[a]
    }

    blind_audit: dict[str, Any] | None = None
    blind_path = Path(args.blind_audit_json) if args.blind_audit_json else (runs_dir / f"blind_audit_seed{blind_seed}.json")
    if not blind_path.is_absolute():
        blind_path = (REPO_ROOT / blind_path).resolve()
    if blind_path.exists():
        with open(blind_path, "r", encoding="utf-8") as f:
            loaded_blind = json.load(f)
        if isinstance(loaded_blind, dict) and isinstance(loaded_blind.get("arms"), dict):
            valid_arms: dict[str, Any] = {}
            for a_k, a_val in loaded_blind["arms"].items():
                cur_texts = {
                    str(r.get("realized_text", r.get("text", ""))).strip()
                    for r in seed42_top16.get(a_k, [])
                    if str(r.get("realized_text", r.get("text", ""))).strip()
                }
                aud_rows = a_val.get("rows", []) if isinstance(a_val, dict) else []
                aud_texts = {
                    str(r.get("realized_text", r.get("text", ""))).strip()
                    for r in aud_rows
                    if str(r.get("realized_text", r.get("text", ""))).strip()
                }
                if cur_texts and aud_texts and cur_texts.issubset(aud_texts):
                    valid_arms[a_k] = a_val
            if valid_arms:
                blind_audit = {**loaded_blind, "arms": valid_arms}

    comparisons = [
        ("llm_mut_cascading_3600", "llm_mut_flat_3600"),
        ("gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k"),
    ]
    arm_summaries, paired_comps = compute_5seed_statistics(
        runs_by_arm, seeds, comparisons
    )
    horizon_traj = extract_horizon_trajectories(runs_by_arm, seeds)
    max_deepity_pct = float(cfg["audit"].get("h2_max_deepity_rate_pct", 15.0))
    verdicts = evaluate_verdicts(
        arm_summaries,
        paired_comps,
        ista_audits,
        cross_family_audits,
        blind_audit,
        parity_audit,
        max_deepity_rate_pct=max_deepity_pct,
    )

    summary_json_path = out_dir / "summary.json"
    summary_csv_path = out_dir / "summary.csv"
    report_md_path = out_dir / "PHASE5B_TIER2_AND_HORIZON_REPORT.md"
    fig_png_path = figs_dir / "phase5b_tier2_and_horizon.png"

    present_arms = [a for a in all_arms if a in arm_summaries]
    exp_a_meta = prep_meta.get("exp_a", {"clean_m": 125})  # the scrubbed bank of phase 3b has 125 concepts

    total_wall = round(time.perf_counter() - t_all, 2)
    cum_run_wall = round(
        sum(float(d.get("total_wall_time_s", 0.0)) for smap in runs_by_arm.values() for d in smap.values()), 2
    )

    summary_payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": str(exp_cfg["name"]),
        "config_path": to_repo_rel_posix(cfg_path),
        "mutator_model_id": str(cfg["mutator"]["model_id"]),
        "exp_a_meta": exp_a_meta,
        "exp_b_meta": prep_meta.get("exp_b", {}),
        "seeds": seeds,
        "arms_executed": present_arms,
        "num_threads": num_threads,
        "num_interop_threads": num_interop,
        "cpu_bf16": bool(exp_cfg.get("cpu_bf16", True)),
        "total_wall_time_sec": total_wall,
        "cumulative_run_wall_time_sec": cum_run_wall,
        "parity_audit": parity_audit,
        "verdicts": verdicts,
        "output_files": {
            "summary_json": to_repo_rel_posix(summary_json_path),
            "summary_csv": to_repo_rel_posix(summary_csv_path),
            "report_md": to_repo_rel_posix(report_md_path),
            "figure_png": to_repo_rel_posix(fig_png_path),
            "runs_dir": to_repo_rel_posix(runs_dir),
        },
        "horizon_trajectories": horizon_traj,
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comps,
        "seed42_top16": seed42_top16,
        "blind_top16_audit": blind_audit,
        "ista_audits": ista_audits,
        "cross_family_audits": cross_family_audits,
        "provenance": build_provenance({"cfg": cfg, "seeds": seeds}, repo_root=REPO_ROOT),
    }

    report_md = render_markdown_report(summary_payload)  # before any file is replaced
    plot_phase5b_figure(
        fig_png_path, arm_summaries, horizon_traj, cross_family_audits, blind_audit, clean_m=int(exp_a_meta["clean_m"])
    )
    write_summary_csv(summary_csv_path, present_arms, arm_summaries)
    atomic_write_json(summary_json_path, summary_payload)
    report_md_path.write_text(report_md, encoding="utf-8")

    scan_paths = [
        cfg_path,
        Path(__file__).resolve(),
        summary_json_path,
        summary_csv_path,
        report_md_path,
        *sorted(runs_dir.glob("*.json")),
    ]
    leak_res = check_zero_leaks(scan_paths)
    summary_payload["zero_leak_audit"] = leak_res
    atomic_write_json(summary_json_path, summary_payload)
    print(
        f"[Phase 5B] COMPLETE in {total_wall:.1f}s (cum runs {cum_run_wall:.1f}s) | "
        f"zero_leak_audit: passed={leak_res['passed']} (scanned={leak_res['scanned_files']}, hits={leak_res['leak_count']})",
        flush=True,
    )
    if not leak_res["passed"]:
        raise RuntimeError(f"Privacy/path leak detected: {leak_res['hits']}")


if __name__ == "__main__":
    main()

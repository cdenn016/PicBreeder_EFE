"""Phase 3 (Table 3 / Hypothesis H2): Broad SAE Concept Prior Calibration,
Anti-Mad-Libs & Discrete EoT Ablation on Track-2 Concept-DAG.

Implements the exact protocol from ``00_MASTER_RESEARCH_PLAN.md`` (§4, §5.2 Phase 3, §5.3 H2):
  - Frozen Teacher: ``google/gemma-3-1b-pt`` (L17, Trunc 18L, BF16, KV-cached EoT wrappers,
    Tail-Continuation Top-16 exact bandpass NLL) + ``google/gemma-scope-2-1b-pt`` (16k JumpReLU,
    ``apply_b_dec_to_input=False``).
  - Reuses the verified frozen whitening projection + 256-concept curated bank from
    ``llm_efe_picbreeder/outputs/shared/phase0_sanity_gemma3_1b/whitening_and_concepts.pt`` (read-only).
  - Substrate: Track-2 ``ConceptDAG`` with ``AtomicLexicon.default()`` screened strictly disjoint
    against target SAE trigger lemmas (``verify_disjoint() == True`` asserted).
  - 5 matched seeds ``[42, 137, 256, 512, 1024]`` x 150 generations (pop=48, M_par=12, 7,200 evals/run)
    across all 8 regimes (7 evolved + 1 matched Random Mad-Libs Null):
      1. ``full_curated_sae_eot``
      2. ``pure_epistemic``
      3. ``fixed_single_concept``
      4. ``no_eot_single_view``
      5. ``naive_all_sae_lse`` (Arm 5a — Theorem 1(1)-(4))
      6. ``naive_zscore_sae`` (Arm 5b — Theorem 1(5) unconditional corpus z-score)
      7. ``no_bald_pragmatic_only``
      8. ``random_madlibs_null``
  - Uniform post-hoc evaluation (canonical V=1, V=2, Tail-NLL, dark matter, R_nat, out-of-sample
    V_audit=5 [3 held-out wrappers + 2 SmoothLLM perturbations], super-additive Delta_comp over
    Top-16 elites, whitened eRank/Vendi/KoLeo/Lag-10 revisit, and Seed-42 Top-16 audit export).
  - Atomic per-(regime, seed) JSON checkpoints with ``--resume`` support, strict 6-thread Zen 5
    CCD pinning, and zero privacy/absolute-path leaks.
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
import csv
import hashlib
import json
import math
import random
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.stats import paired_t_interval
from llm_efe_picbreeder.diagnostics.h4_gates import required_wins
from llm_efe_picbreeder.diagnostics.run_records import (
    code_line,
    code_record,
    group_by_code,
    load_archive_vectors,
    save_archive_vectors,
)
from llm_efe_picbreeder.diagnostics.stage2_controls import export_blinded_audit

from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    compare_archives_at_equal_size,
    compute_diversity_suite,
    count_distinct_text_clusters,
    equal_size_markdown,
    exact_sign_flip_pvalue,
    lag_revisit_rate,
    multi_view_fp_report,
    paired_seed_stats,
    summarize_seeds,
)
from llm_efe_picbreeder.engine.branching_archive import ArchiveEntry, SymmetricConceptArchive
from llm_efe_picbreeder.engine.cascading_exaptation import (
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2SubstrateHooks,
)
from llm_efe_picbreeder.observer.baselines import (
    NaiveAllSaeLseScorer,
    NaiveZScoreSaeScorer,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_concept_dag import (
    AtomicLexicon,
    ConceptDAG,
    ConceptDAGConfig,
    ConceptInnovationTracker,
    ConceptSpeciator,
    DeterministicRealizer,
    RandomMadLibsNullGenerator,
    ScreenedLexicon,
    check_lemma_uniqueness,
    collect_trigger_tokens_from_bank,
    compute_super_additive_emergence,
    count_words,
    create_initial_dag,
    extract_content_words,
    mutate_dag,
    reproduce_population,
    screen_lexicon_against_targets,
    validate_dag_invariants,
)
from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    DiffMeanProbeBank,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    DEFAULT_EOT_WRAPPERS_V5,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_r_nat,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder, encoder_options
from llm_efe_picbreeder.teacher.pure_sae import load_gemma_scope2_sae
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PKG_ROOT / "configs" / "phase3_sae_eot_ablation.yaml"

ALL_REGIMES: tuple[str, ...] = (
    "full_curated_sae_eot",
    "pure_epistemic",
    "fixed_single_concept",
    "no_eot_single_view",
    "naive_all_sae_lse",
    "naive_zscore_sae",
    "no_bald_pragmatic_only",
    "random_madlibs_null",
)

REGIME_DISPLAY_NAMES: dict[str, str] = {
    "full_curated_sae_eot": "Full (Curated SAE + EoT + BALD)",
    "pure_epistemic": "Pure Epistemic (BALD Only)",
    "fixed_single_concept": "Fixed Single-Concept",
    "no_eot_single_view": "No-EoT (V=1 Single-View)",
    "naive_all_sae_lse": "Naive All-SAE LSE (Arm 5a)",
    "naive_zscore_sae": "Naive Z-Score SAE (Arm 5b)",
    "no_bald_pragmatic_only": "No-BALD (Pragmatic Only)",
    "random_madlibs_null": "Random Mad-Libs Null",
}


# ---------------------------------------------------------------------------
# Path Hygiene, Atomic I/O & Zero-Leak Guard
# ---------------------------------------------------------------------------


def to_repo_rel_posix(path: Path) -> str:
    """Return the repo-relative POSIX path when ``path`` lies under the repo, else the absolute POSIX path.

    An absolute fallback path under a user directory is still caught by ``check_zero_leaks``, which
    runs after ``summary.json`` is written.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def check_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    """Scan output artifacts for personal usernames, file:// URLs, or absolute Windows paths."""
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
        if p.suffix.lower() not in (".json", ".csv", ".md", ".yaml", ".yml", ".txt"):
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in patterns:
            if pat.search(text):
                hits.append({"file": to_repo_rel_posix(p), "pattern": label})
    return {"scanned_files": scanned, "leak_count": len(hits), "hits": hits, "passed": len(hits) == 0}


# ---------------------------------------------------------------------------
# Reference Corpus & Phase-0 Frozen Artifact Loading
# ---------------------------------------------------------------------------


def load_reference_corpus(n_ref: int = 1024, n_val: int = 512, seed: int = 42) -> tuple[list[str], str]:
    """Load exact same deterministic WikiText-2 reference corpus used in Phase 0.

    Fails if the corpus cannot be read or is too small: a corpus of other sentences would give other moments.
    """
    from datasets import load_dataset

    clean_re = re.compile(r"\s+")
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
        raise RuntimeError(f"WikiText-2 gives {len(candidates)} passages, but {n_ref + n_val} are needed")
    rng = random.Random(seed)
    chosen = rng.sample(candidates, n_ref + n_val)
    return chosen[:n_ref], "Salesforce/wikitext:wikitext-2-raw-v1 (cached)"


def load_phase0_whitening_and_bank(pt_path: Path) -> tuple[FrozenWhiteningProjection, CuratedConceptBank, dict[str, Any]]:
    """Load verified frozen whitening projection + 256-concept curated bank read-only."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    whitening = FrozenWhiteningProjection.from_state_dict(ckpt["whitening_state_dict"])
    cb_d = ckpt["concept_bank"]

    neg_dm_d = cb_d.get("neg_diffmean_probes")
    neg_dm = (
        DiffMeanProbeBank(
            names=tuple(neg_dm_d["names"]),
            directions=neg_dm_d["directions"].detach().cpu().float(),
            null_means=neg_dm_d["null_means"].detach().cpu().float(),
            null_stds=neg_dm_d["null_stds"].detach().cpu().float(),
            kappa=float(neg_dm_d["kappa"]),
            b0=float(neg_dm_d["b0"]),
        )
        if neg_dm_d is not None
        else None
    )
    pos_dm_d = cb_d.get("pos_diffmean_probes")
    pos_dm = (
        DiffMeanProbeBank(
            names=tuple(pos_dm_d["names"]),
            directions=pos_dm_d["directions"].detach().cpu().float(),
            null_means=pos_dm_d["null_means"].detach().cpu().float(),
            null_stds=pos_dm_d["null_stds"].detach().cpu().float(),
            kappa=float(pos_dm_d["kappa"]),
            b0=float(pos_dm_d["b0"]),
        )
        if pos_dm_d is not None
        else None
    )
    bank = CuratedConceptBank(
        pos_sae_indices=cb_d["pos_sae_indices"].detach().cpu().long(),
        pos_scales=cb_d["pos_scales"].detach().cpu().float(),
        pos_frequencies=cb_d["pos_frequencies"].detach().cpu().float(),
        pos_top_tokens=[list(t) for t in cb_d["pos_top_tokens"]],
        neg_sae_indices=cb_d["neg_sae_indices"].detach().cpu().long(),
        neg_scales=cb_d["neg_scales"].detach().cpu().float(),
        pos_diffmean_probes=pos_dm,
        neg_diffmean_probes=neg_dm,
        stage_stats=dict(cb_d.get("stage_stats", {})),
    )
    meta = {
        "tier_name": str(ckpt.get("tier_name", "Tier 1 (Gemma-3-1B L17 + Gemma Scope 2 16k)")),
        "model_id": str(ckpt.get("model_id", "google/gemma-3-1b-pt")),
        "hook_layer": int(ckpt.get("hook_layer", 17)),
        "hook_site": str(ckpt.get("hook_site", "resid_post")),
        "d_model": int(ckpt.get("d_model", 1152)),
        "d_sae": int(ckpt.get("d_sae", 16384)),
        "sae_kind": str(ckpt.get("sae_kind", "jumprelu")),
        "apply_b_dec_to_input": bool(ckpt.get("apply_b_dec_to_input", False)),
        "num_pos_concepts": bank.total_pos_concepts,
        "num_neg_controls": bank.total_neg_controls,
        "whitening_d_out": whitening.d_out,
        "whitening_r_rogue": whitening.r_rogue,
        "chordal_quantiles": [float(x) for x in whitening.chordal_quantiles],
    }
    return whitening, bank, meta


def make_concept_labels(bank: CuratedConceptBank) -> tuple[str, ...]:
    labels: list[str] = []
    for idx_i, fid in enumerate(bank.pos_sae_indices.tolist()):
        toks = bank.pos_top_tokens[idx_i] if idx_i < len(bank.pos_top_tokens) else []
        tag = toks[0] if toks else f"sae_{fid}"
        labels.append(f"c{idx_i:03d}_{tag}")
    if bank.pos_diffmean_probes is not None:
        for name in bank.pos_diffmean_probes.names:
            labels.append(f"probe_{name}")
    return tuple(labels)


@torch.inference_mode()
def load_or_fit_naive_zscore_scorer(
    encoder: LLMTeacherSAEEncoder,
    cache_path: Path,
    *,
    teacher: dict[str, Any],
    tau: float = 15.0,
    top_q: float = 0.20,
    n_ref: int = 1024,
    n_val: int = 512,
    corpus_seed: int = 42,
    batch_size: int = 32,
    max_length: int = 96,
) -> tuple[NaiveZScoreSaeScorer, dict[str, Any]]:
    """Load cached or fit unconditional corpus (mu, sigma, doc_freq) across all 16,384 SAE latents.

    ``teacher`` is that section of the configuration; its model and SAE are part of the key of the cache. Caches written
    before the key named them are still read, with a note.
    """
    names = {k: str(teacher[k]) for k in ("model_id", "sae_repo_id", "width", "l0")}
    settings = {
        "hook_layer": int(getattr(encoder, "hook_layer", -1)),
        "hook_site": str(getattr(encoder, "hook_site", "")),
        "d_sae": int(getattr(getattr(encoder, "sae", None), "d_sae", -1)),
        "top_q": float(top_q),
        "n_ref": int(n_ref),
        "n_val": int(n_val),
        "corpus_seed": int(corpus_seed),
        "max_length": int(max_length),
    }
    cache_config = {**names, **settings}
    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=False)
        unnamed = saved.get("cache_config") == {"model_id": "", **settings}
        if unnamed:
            print(f"[Phase 3] {cache_path.name} does not name the teacher it was made with; it is used as it is.", flush=True)
        if unnamed or saved.get("cache_config") == cache_config:
            scorer = NaiveZScoreSaeScorer.from_moments(saved["mu"], saved["sigma"], tau=tau)
            return scorer, dict(saved.get("meta", {}))

    t0 = time.perf_counter()
    ref_texts, source = load_reference_corpus(n_ref=n_ref, n_val=n_val, seed=corpus_seed)
    chunks: list[torch.Tensor] = []
    for st in range(0, len(ref_texts), batch_size):
        ch = ref_texts[st : st + batch_size]
        enc = encoder.encode_batch(
            ch,
            prefix_kv=None,
            concept_idx=None,
            top_q=top_q,
            max_length=max_length,
            return_hidden_at_hook=False,
            return_dark_matter=False,
        )
        assert enc.sae_pooled is not None
        chunks.append(enc.sae_pooled.detach().cpu().float())

    ref_acts = torch.cat(chunks, dim=0)  # (N_ref, D_SAE)
    scorer = NaiveZScoreSaeScorer(tau=tau).fit(ref_acts)
    doc_freq = (ref_acts > 0.0).float().mean(dim=0)
    elapsed = time.perf_counter() - t0
    meta = {
        "corpus_source": source,
        "n_ref": int(ref_acts.shape[0]),
        "d_sae": int(ref_acts.shape[1]),
        "active_features": int((scorer.sigma > scorer.eps).sum().item()) if scorer.sigma is not None else 0,
        "fit_wall_time_s": round(elapsed, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "mu": scorer.mu,
            "sigma": scorer.sigma,
            "doc_freq": doc_freq,
            "meta": meta,
            "cache_config": cache_config,
        },
        tmp,
    )
    os.replace(tmp, cache_path)
    return scorer, meta


# ---------------------------------------------------------------------------
# Exact Bit-Faithful Text-Deduplicating Teacher Evaluation Adapters
# ---------------------------------------------------------------------------


class SharedCuratedTeacherCache:
    """Exact LRU cache for deterministic frozen-teacher V=2 curated encodings & View-0 NLL.

    Dramatically accelerates duplicate elites / phenotype-preserved splits / converged regimes
    while returning exact deterministic teacher representations and NLLs.
    """

    def __init__(
        self,
        eot_v2: MultiWrapperDiscreteEoT,
        bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        *,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        nat_cfg: NaturalnessConfig | None = None,
        max_entries: int = 24000,
    ) -> None:
        self.eot_v2 = eot_v2
        self.bank = bank
        self.whitening = whitening
        self.tau = float(tau)
        self.top_q = float(top_q)
        self.max_length = int(max_length)
        self.nat_cfg = nat_cfg or eot_v2.naturalness_config
        self.max_entries = int(max_entries)
        self.concept_labels = make_concept_labels(bank)

        # Maps exact text -> dict of CPU tensors (V=2 and separate V=1 caches)
        self._enc_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._enc_cache_v1: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._nll_cache: OrderedDict[str, float] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.nll_hits = 0
        self.nll_misses = 0

    def _put_enc(self, key: str, val: dict[str, Any]) -> None:
        self._enc_cache[key] = val
        self._enc_cache.move_to_end(key)
        while len(self._enc_cache) > self.max_entries:
            self._enc_cache.popitem(last=False)

    def _put_enc_v1(self, key: str, val: dict[str, Any]) -> None:
        self._enc_cache_v1[key] = val
        self._enc_cache_v1.move_to_end(key)
        while len(self._enc_cache_v1) > self.max_entries:
            self._enc_cache_v1.popitem(last=False)

    def _put_nll(self, key: str, val: float) -> None:
        self._nll_cache[key] = float(val)
        self._nll_cache.move_to_end(key)
        while len(self._nll_cache) > self.max_entries:
            self._nll_cache.popitem(last=False)

    @torch.inference_mode()
    def evaluate_curated(
        self,
        texts: Sequence[str],
        *,
        num_views: int = 2,
        need_tail_nll: bool = True,
        compute_dark_matter: bool = True,
    ) -> dict[str, Any]:
        """Encode ``texts`` with deduplication + LRU reuse; supports ``num_views`` in {1, 2}."""
        if num_views not in (1, 2):
            raise ValueError(f"num_views must be 1 or 2, got {num_views}")
        text_list = [str(t) for t in texts]
        b_size = len(text_list)

        # Identify unique texts missing from cache
        missing_order: list[str] = []
        missing_set: set[str] = set()
        for t in text_list:
            if t in self._enc_cache:
                self._enc_cache.move_to_end(t)
                self.cache_hits += 1
            elif num_views == 1 and t in self._enc_cache_v1:
                self._enc_cache_v1.move_to_end(t)
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                if t not in missing_set:
                    missing_set.add(t)
                    missing_order.append(t)

        # Keep live V0 hook batch strictly for newly encoded uncached texts (for zero-overhead Tail-NLL)
        live_v0_batch = None
        live_text_to_pos: dict[str, int] = {}

        if missing_order:
            if num_views == 2:
                # Encode BOTH views (computing dark matter on View 0 to cut full-16k decode in half
                # while keeping View-0 exact dark matter; post-hoc audit checks full exact dark matter)
                vb0 = self.eot_v2.encoder.encode_batch(
                    missing_order,
                    prefix_kv=self.eot_v2.prefix_caches[0],
                    concept_idx=self.bank.all_sae_indices,
                    top_q=self.top_q,
                    max_length=self.max_length,
                    return_hidden_at_hook=need_tail_nll,
                    return_dark_matter=compute_dark_matter,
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
                pooled = torch.stack([vb0.pooled_residual, vb1.pooled_residual], dim=1)  # (U, 2, d)
                assert vb0.sae_pooled is not None and vb1.sae_pooled is not None
                sae_p = torch.stack([vb0.sae_pooled, vb1.sae_pooled], dim=1)  # (U, 2, M+A)
                dm0 = vb0.dark_matter if vb0.dark_matter is not None else torch.zeros((len(missing_order),))
                clens = vb0.content_lengths
                live_v0_batch = vb0
            else:
                # Single-view (View 0 ONLY — 2x faster! Cached separately only if not in V2 cache)
                vb0 = self.eot_v2.encoder.encode_batch(
                    missing_order,
                    prefix_kv=self.eot_v2.prefix_caches[0],
                    concept_idx=self.bank.all_sae_indices,
                    top_q=self.top_q,
                    max_length=self.max_length,
                    return_hidden_at_hook=need_tail_nll,
                    return_dark_matter=compute_dark_matter,
                )
                pooled = vb0.pooled_residual.unsqueeze(1)  # (U, 1, d)
                assert vb0.sae_pooled is not None
                sae_p = vb0.sae_pooled.unsqueeze(1)  # (U, 1, M+A)
                dm0 = vb0.dark_matter if vb0.dark_matter is not None else torch.zeros((len(missing_order),))
                clens = vb0.content_lengths
                live_v0_batch = vb0

            z_w = self.whitening.transform(pooled, dtype=torch.float32)  # (U, V, d')
            cal = self.bank.score_calibrated(sae_p, z_white=z_w, r_nat=None, tau=self.tau)
            u_det = cal["s_pos"] - cal["max_neg"].unsqueeze(-1)

            for u_i, t in enumerate(missing_order):
                live_text_to_pos[t] = u_i
                entry = {
                    "num_views": num_views,
                    "raw_residuals": pooled[u_i],
                    "z_white": z_w[u_i],
                    "s_pos": cal["s_pos"][u_i],
                    "s_neg": cal["s_neg"][u_i],
                    "u_broad": cal["u_broad"][u_i],
                    "margin": cal["margin"][u_i],
                    "u_detail": u_det[u_i],
                    "dark_matter": float(dm0[u_i].item()),
                    "content_length": int(clens[u_i].item()),
                }
                # Store V=2 into shared V=2 cache and V=1 into dedicated V=1 cache
                if num_views == 2:
                    self._put_enc(t, entry)
                else:
                    self._put_enc_v1(t, entry)

        # Assemble batch tensors
        items = []
        for t in text_list:
            if t in self._enc_cache:
                ent = self._enc_cache[t]
                if num_views == 1 and ent["num_views"] == 2:
                    items.append(
                        {
                            "raw_residuals": ent["raw_residuals"][:1],
                            "z_white": ent["z_white"][:1],
                            "s_pos": ent["s_pos"][:1],
                            "s_neg": ent["s_neg"][:1],
                            "u_broad": ent["u_broad"][:1],
                            "margin": ent["margin"][:1],
                            "u_detail": ent["u_detail"][:1],
                            "dark_matter": ent["dark_matter"],
                            "content_length": ent["content_length"],
                        }
                    )
                else:
                    items.append(ent)
            else:
                items.append(self._enc_cache_v1[t])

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
            nll=None,
            texts=text_list,
            lengths=clens_t,
            dark_matter=dm,
            config=self.nat_cfg,
        )

        def _tail_nll(indices: Sequence[int]) -> torch.Tensor:
            idx_list = [int(i) for i in indices]
            out = torch.empty((len(idx_list),), dtype=torch.float32)
            from_live_pos: list[tuple[int, str, int]] = []
            need_reencode: list[tuple[int, str]] = []
            seen_live_t: dict[str, list[int]] = {}
            seen_re_t: dict[str, list[int]] = {}

            for local_j, pop_i in enumerate(idx_list):
                txt = text_list[pop_i]
                if txt in self._nll_cache:
                    self._nll_cache.move_to_end(txt)
                    out[local_j] = self._nll_cache[txt]
                    self.nll_hits += 1
                elif live_v0_batch is not None and txt in live_text_to_pos:
                    self.nll_misses += 1
                    seen_live_t.setdefault(txt, []).append(local_j)
                else:
                    self.nll_misses += 1
                    seen_re_t.setdefault(txt, []).append(local_j)

            if seen_live_t and live_v0_batch is not None:
                live_texts = list(seen_live_t.keys())
                live_indices = [live_text_to_pos[t] for t in live_texts]
                nll_vals = self.eot_v2.encoder.compute_tail_nll(live_v0_batch, indices=live_indices)
                for k_i, t in enumerate(live_texts):
                    val = float(nll_vals[k_i].item())
                    self._put_nll(t, val)
                    for lj in seen_live_t[t]:
                        out[lj] = val

            if seen_re_t:
                re_texts = list(seen_re_t.keys())
                vb_re = self.eot_v2.encoder.encode_batch(
                    re_texts,
                    prefix_kv=self.eot_v2.prefix_caches[0],
                    concept_idx=self.bank.all_sae_indices,
                    top_q=self.top_q,
                    max_length=self.max_length,
                    return_hidden_at_hook=True,
                    return_dark_matter=False,
                    run_sae=False,  # only the hidden states are read
                )
                nll_re = self.eot_v2.encoder.compute_tail_nll(vb_re)
                for k_i, t in enumerate(re_texts):
                    val = float(nll_re[k_i].item())
                    self._put_nll(t, val)
                    for lj in seen_re_t[t]:
                        out[lj] = val

            return out

        return {
            "texts": text_list,
            "raw_residuals": raw_res,
            "z_white": z_white,
            "s_pos": s_pos,
            "s_neg": s_neg,
            "u_broad_views": u_broad,
            "margin_views": margin,
            "u_detail_views": u_detail,
            "best_concept_idx": best_c,
            "concept_labels": self.concept_labels,
            "r_nat_pre_nll": r_nat_pre,
            "num_views": num_views,
            "content_lengths": clens_t,
            "dark_matter": dm,
            "tail_nll_fn": _tail_nll if need_tail_nll else None,
            "naturalness_config": self.nat_cfg,
        }


def make_regime_evaluator(
    regime: str,
    *,
    shared_cache: SharedCuratedTeacherCache,
    eot_v2: MultiWrapperDiscreteEoT,
    bank: CuratedConceptBank,
    whitening: FrozenWhiteningProjection,
    nat_cfg: NaturalnessConfig,
    tau: float = 15.0,
    top_q: float = 0.20,
    max_length: int = 128,
    target_concept_idx: int | None = None,
    naive_zscore_scorer: NaiveZScoreSaeScorer | None = None,
    naive_feature_log: dict[str, Any] | None = None,
) -> Any:
    """Build exact regime-specific evaluator returning ``Track2BatchEval``."""
    raw_labels = tuple(f"raw_sae_{i}" for i in range(int(eot_v2.encoder.sae.d_sae))) if eot_v2.encoder.sae is not None else ()
    naive_lse_scorer = NaiveAllSaeLseScorer(tau=tau)

    if regime in ("full_curated_sae_eot", "no_bald_pragmatic_only"):
        def _eval_full(texts: Sequence[str], **_: Any) -> Track2BatchEval:
            d = shared_cache.evaluate_curated(texts, num_views=2, need_tail_nll=True)
            return Track2BatchEval(**d)
        return _eval_full

    if regime == "no_eot_single_view":
        def _eval_v1(texts: Sequence[str], **_: Any) -> Track2BatchEval:
            d = shared_cache.evaluate_curated(texts, num_views=1, need_tail_nll=True)
            return Track2BatchEval(**d)
        return _eval_v1

    if regime == "pure_epistemic":
        def _eval_pure_epi(texts: Sequence[str], **_: Any) -> Track2BatchEval:
            d = shared_cache.evaluate_curated(texts, num_views=2, need_tail_nll=False)
            b, v, m = d["s_pos"].shape
            return Track2BatchEval(
                texts=d["texts"],
                raw_residuals=d["raw_residuals"],
                z_white=d["z_white"],
                s_pos=d["s_pos"],
                s_neg=d["s_neg"],
                u_broad_views=torch.zeros((b, v), dtype=torch.float32),
                margin_views=torch.full((b, v), -1.0, dtype=torch.float32),
                u_detail_views=torch.zeros((b, v, m), dtype=torch.float32),
                best_concept_idx=d["best_concept_idx"],
                concept_labels=d["concept_labels"],
                r_nat_pre_nll=torch.zeros((b,), dtype=torch.float32),
                num_views=2,
                content_lengths=d["content_lengths"],
                dark_matter=d["dark_matter"],
                tail_nll_fn=None,
                naturalness_config=nat_cfg,
            )
        return _eval_pure_epi

    if regime == "fixed_single_concept":
        if target_concept_idx is None:
            raise ValueError("fixed_single_concept requires target_concept_idx.")
        c_tgt = int(target_concept_idx)

        def _eval_fixed(texts: Sequence[str], **_: Any) -> Track2BatchEval:
            d = shared_cache.evaluate_curated(texts, num_views=2, need_tail_nll=True)
            b = len(d["texts"])
            tgt_views = d["u_detail_views"][:, :, c_tgt]  # (B, 2)
            return Track2BatchEval(
                texts=d["texts"],
                raw_residuals=d["raw_residuals"],
                z_white=d["z_white"],
                s_pos=d["s_pos"],
                s_neg=d["s_neg"],
                u_broad_views=tgt_views,
                margin_views=tgt_views,
                u_detail_views=d["u_detail_views"],
                best_concept_idx=torch.full((b,), c_tgt, dtype=torch.long),
                concept_labels=d["concept_labels"],
                r_nat_pre_nll=d["r_nat_pre_nll"],
                num_views=2,
                content_lengths=d["content_lengths"],
                dark_matter=d["dark_matter"],
                tail_nll_fn=d["tail_nll_fn"],
                naturalness_config=nat_cfg,
            )
        return _eval_fixed

    if regime in ("naive_all_sae_lse", "naive_zscore_sae"):
        if regime == "naive_zscore_sae" and naive_zscore_scorer is None:
            raise ValueError("naive_zscore_sae requires fitted naive_zscore_scorer.")

        @torch.inference_mode()
        def _eval_naive(texts: Sequence[str], **_: Any) -> Track2BatchEval:
            text_list = [str(t) for t in texts]
            # Deduplicate within batch for exact speedup
            uniq_texts: list[str] = []
            t_to_u: dict[str, int] = {}
            inv_idx: list[int] = []
            for t in text_list:
                if t not in t_to_u:
                    t_to_u[t] = len(uniq_texts)
                    uniq_texts.append(t)
                inv_idx.append(t_to_u[t])

            vb0 = eot_v2.encoder.encode_batch(
                uniq_texts,
                prefix_kv=eot_v2.prefix_caches[0],
                concept_idx=None,
                top_q=top_q,
                max_length=max_length,
                return_hidden_at_hook=True,
                return_dark_matter=False,
            )
            vb1 = eot_v2.encoder.encode_batch(
                uniq_texts,
                prefix_kv=eot_v2.prefix_caches[1],
                concept_idx=None,
                top_q=top_q,
                max_length=max_length,
                return_hidden_at_hook=False,
                return_dark_matter=False,
            )
            assert vb0.sae_pooled is not None and vb1.sae_pooled is not None
            inv_t = torch.tensor(inv_idx, dtype=torch.long)

            pooled_u = torch.stack([vb0.pooled_residual, vb1.pooled_residual], dim=1)  # (U, 2, d)
            sae_u = torch.stack([vb0.sae_pooled, vb1.sae_pooled], dim=1)  # (U, 2, D_SAE)
            z_u = whitening.transform(pooled_u, dtype=torch.float32)

            if regime == "naive_all_sae_lse":
                sc = naive_lse_scorer.score(sae_u)
                det_u = sae_u  # raw unbounded activations
            else:
                assert naive_zscore_scorer is not None
                sc = naive_zscore_scorer.score(sae_u)
                det_u = sc["z_scores"]

            best_u = sc["best_concept_idx_eot"].long()  # (U,)
            if naive_feature_log is not None:
                counts = naive_feature_log.setdefault("winning_feature_counts", {})
                max_vals = naive_feature_log.setdefault("max_raw_scores", [])
                for ui in range(len(uniq_texts)):
                    fid = str(int(best_u[ui].item()))
                    counts[fid] = counts.get(fid, 0) + 1
                max_vals.append(float(sc["margin"].max().item()))

            # Expand back to full batch B; store compact 1-col detail trick? No, Track2CascadingRunner
            # indexes u_detail_views[row_arange, :, best_c], so pass full (B, 2, D_SAE) cleanly
            # while passing compact curated s_pos? Actually Track2CascadingRunner stores s_pos[i].mean(0)
            # in ArchiveEntry — to keep ArchiveEntry lightweight we map only unique winning indices!
            # Wait: remapping batch-local unique winning features avoids storing 16k vectors in archive
            # while keeping u_detail_views[row, :, local_c] 100% mathematically identical!
            uniq_win_fids = sorted(set(int(x) for x in best_u.tolist()))
            fid_to_local = {fid: j for j, fid in enumerate(uniq_win_fids)}
            win_t = torch.tensor(uniq_win_fids, dtype=torch.long)
            det_compact_u = det_u.index_select(-1, win_t)  # (U, 2, K_win)
            local_best_u = torch.tensor([fid_to_local[int(x)] for x in best_u.tolist()], dtype=torch.long)
            local_labels = tuple(raw_labels[fid] for fid in uniq_win_fids)

            raw_res = pooled_u.index_select(0, inv_t)
            z_white = z_u.index_select(0, inv_t)
            u_broad = sc["u_broad"].index_select(0, inv_t)
            margin = sc["margin"].index_select(0, inv_t)
            det_compact = det_compact_u.index_select(0, inv_t)
            best_local = local_best_u.index_select(0, inv_t)
            clens = vb0.content_lengths.index_select(0, inv_t)
            r_nat_pre = compute_r_nat(
                nll=None, texts=text_list, lengths=clens, dark_matter=None, config=nat_cfg
            )

            def _tail_nll(indices: Sequence[int]) -> torch.Tensor:
                idx_list = [int(i) for i in indices]
                out = torch.empty((len(idx_list),), dtype=torch.float32)
                miss_by_t: dict[str, list[int]] = {}
                for lj, pi in enumerate(idx_list):
                    t = text_list[pi]
                    if t in shared_cache._nll_cache:
                        out[lj] = shared_cache._nll_cache[t]
                    else:
                        miss_by_t.setdefault(t, []).append(lj)
                if miss_by_t:
                    m_texts = list(miss_by_t.keys())
                    m_u = [t_to_u[t] for t in m_texts]
                    nll_vals = eot_v2.encoder.compute_tail_nll(vb0, indices=m_u)
                    for ki, t in enumerate(m_texts):
                        v = float(nll_vals[ki].item())
                        shared_cache._put_nll(t, v)
                        for lj in miss_by_t[t]:
                            out[lj] = v
                return out

            return Track2BatchEval(
                texts=text_list,
                raw_residuals=raw_res,
                z_white=z_white,
                s_pos=det_compact,
                s_neg=torch.zeros((len(text_list), 2, 1), dtype=torch.float32),
                u_broad_views=u_broad,
                margin_views=margin,
                u_detail_views=det_compact,
                best_concept_idx=best_local,
                concept_labels=local_labels,
                r_nat_pre_nll=r_nat_pre,
                num_views=2,
                content_lengths=clens,
                dark_matter=None,
                tail_nll_fn=_tail_nll,
                naturalness_config=nat_cfg,
            )

        return _eval_naive

    raise ValueError(f"Unsupported evolved regime: {regime!r}")


# ---------------------------------------------------------------------------
# Track-2 Concept-DAG Hooks (Zero Leakage for Pure Epistemic!)
# ---------------------------------------------------------------------------


def build_concept_dag_hooks(
    lexicon: ScreenedLexicon,
    realizer: DeterministicRealizer,
    dag_cfg: ConceptDAGConfig,
    *,
    pure_epistemic_observer: WhitenedBatchRffBlrObserver | None = None,
    shared_cache: SharedCuratedTeacherCache | None = None,
    last_population_holder: list[ConceptDAG] | None = None,
) -> Track2SubstrateHooks:
    """Build decoupled ``Track2SubstrateHooks`` for Track-2 ``ConceptDAG`` evolution."""
    tracker = ConceptInnovationTracker()
    speciator = ConceptSpeciator(dag_cfg)

    def init_population(pop_size: int, rng: random.Random) -> list[ConceptDAG]:
        pop = [create_initial_dag(lexicon, tracker, rng) for _ in range(pop_size)]
        speciator.speciate(pop, rng)
        if last_population_holder is not None:
            last_population_holder[:] = [g.clone() for g in pop]
        return pop

    def reproduce(
        parents: Sequence[ConceptDAG],
        parent_scores: Sequence[float],
        pop_size: int,
        rng: random.Random,
        *,
        generation: int = 1,
        elitism: int = 2,
        branch_parents: Sequence[ConceptDAG] | None = None,
        injected_genomes: Sequence[ConceptDAG] | None = None,
    ) -> list[ConceptDAG]:
        # For pure_epistemic, rank elitism & crossover strictly by epistemic BALD (never pragmatic u_eot!)
        if pure_epistemic_observer is not None and shared_cache is not None:
            p_texts = realizer.realize_batch(parents)
            ev = shared_cache.evaluate_curated(p_texts, num_views=2, need_tail_nll=False, compute_dark_matter=False)
            eff_scores = pure_epistemic_observer.score(ev["raw_residuals"]).score.detach().cpu().tolist()
        else:
            eff_scores = [float(s) for s in parent_scores]

        pool = list(parents)
        scores = list(eff_scores)
        elite_idxs = list(range(len(parents)))
        injected: list[ConceptDAG] = []

        if injected_genomes:
            for g in injected_genomes:
                injected.append(
                    g.clone(
                        new_genome_id=tracker.next_genome_id(),
                        parents=(g.genome_id,),
                        generation=generation,
                        is_burst_refined=False,
                    )
                )

        if branch_parents:
            min_sc = min(scores) if scores else 0.0
            for bp in branch_parents:
                child = bp.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parents=(bp.genome_id,),
                    generation=generation,
                    is_burst_refined=False,
                )
                mutate_dag(child, rng, tracker, lexicon, config=dag_cfg)
                injected.append(child)
                pool.append(bp)
                scores.append(min_sc)

        rem = max(0, int(pop_size) - len(injected))
        local_cfg = ConceptDAGConfig(
            max_nodes=dag_cfg.max_nodes,
            max_depth=dag_cfg.max_depth,
            salience_threshold=dag_cfg.salience_threshold,
            elitism=min(int(elitism), rem),
            legacy_operators=dag_cfg.legacy_operators,
        )
        offspring = (
            reproduce_population(
                pool,
                scores,
                list(range(len(pool))),
                rem,
                tracker,
                lexicon,
                rng,
                config=local_cfg,
                generation=generation,
                elite_pool_indices=elite_idxs,
            )
            if rem > 0
            else []
        )
        next_pop = (injected + offspring)[:pop_size]
        speciator.speciate(next_pop, rng)
        if last_population_holder is not None:
            last_population_holder[:] = [g.clone() for g in next_pop]
        return next_pop

    def mutate_burst(
        src: ConceptDAG,
        n: int,
        rng: random.Random,
        *,
        generation: int = 0,
        burst_id: int = 0,
    ) -> list[ConceptDAG]:
        out = [
            src.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(src.genome_id,),
                generation=generation,
            )
        ]
        for _ in range(max(0, n - 1)):
            c = src.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(src.genome_id,),
                generation=generation,
            )
            mutate_dag(c, rng, tracker, lexicon, config=dag_cfg)
            out.append(c)
        return out

    return Track2SubstrateHooks(
        init_population=init_population,
        reproduce=reproduce,
        realize_batch=lambda dags: realizer.realize_batch(dags),
        mutate_burst=mutate_burst,
    )


# ---------------------------------------------------------------------------
# Out-of-Sample V_audit = 5 & Super-Additive Delta_comp Uniform Auditor
# ---------------------------------------------------------------------------


def smoothllm_char_perturb(text: str, seed: int, rate: float = 0.05) -> str:
    """SmoothLLM character-swap perturbation (Robey et al., 2023, q=5%)."""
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
    """SmoothLLM discrete word-token swap/drop perturbation testing token-level fragility."""
    rng = random.Random(seed)
    words = text.split()
    if len(words) <= 4:
        return smoothllm_char_perturb(text, seed + 17, rate=0.05)
    # Deterministically drop 1 interior word (never first/last punctuation-bearing word)
    # and swap one adjacent interior pair if long enough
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


class UniformPhase3Auditor:
    """Identical post-hoc auditor applied across ALL 8 Phase-3 regimes.

    Computes for every candidate DAG/text:
      1. Canonical V=1 (View-0) & V=2 (training wrappers) curated calibrated SAE + D_- scores;
      2. Exact full-depth Tail-Continuation NLL & full-16k SAE dark-matter ratio & R_nat;
      3. Out-of-sample V_audit=5 scores (3 held-out wrappers + 2 SmoothLLM perturbations),
         plus held-out-wrapper-only V_ho=3 diagnostics;
      4. Super-Additive Compositional Emergence Delta_comp(g) over Top-16 elites, against every content word of the
         printed text (``words_from_text``), or against the leaves stored in the genome, which miss the verbs and the
         nouns that the realizer supplied (the rule of the runs stored before 2026-12-22);
      5. Whitened eRank, Vendi Score, KoLeo, Semantic Entropy, and Lag-10 Revisit Rate.
    """

    def __init__(
        self,
        encoder: LLMTeacherSAEEncoder,
        bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        realizer: DeterministicRealizer,
        *,
        nat_cfg: NaturalnessConfig,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        char_rate: float = 0.05,
        token_drop_count: int = 1,
        delta_comp_threshold: float = 0.15,
        revisit_lag: int = 10,
        revisit_cos_threshold: float = 0.95,
        semantic_cos_threshold: float = 0.80,
        v_audit_views: int = 5,
        words_from_text: bool = True,
    ) -> None:
        self.encoder = encoder
        self.bank = bank
        self.whitening = whitening
        self.realizer = realizer
        self.nat_cfg = nat_cfg
        self.tau = float(tau)
        self.top_q = float(top_q)
        self.max_length = int(max_length)
        self.char_rate = float(char_rate)
        self.token_drop_count = int(token_drop_count)
        self.delta_comp_threshold = float(delta_comp_threshold)
        self.revisit_lag = int(revisit_lag)
        self.revisit_cos_threshold = float(revisit_cos_threshold)
        self.semantic_cos_threshold = float(semantic_cos_threshold)
        self.words_from_text = bool(words_from_text)
        self.concept_labels = make_concept_labels(bank)

        # V_audit = held-out wrappers + 2 SmoothLLM perturbations (char jitter, token drop).
        ho_wrappers = DEFAULT_EOT_WRAPPERS_V5[2:5]
        check_v_audit_views(int(v_audit_views), len(ho_wrappers) + 2)
        self.eot_v2 = MultiWrapperDiscreteEoT(encoder, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_cfg)
        self.eot_ho3 = MultiWrapperDiscreteEoT(encoder, ho_wrappers, naturalness_config=nat_cfg)
        self.eot_p_char = MultiWrapperDiscreteEoT(encoder, (DEFAULT_EOT_WRAPPERS_V5[2],), naturalness_config=nat_cfg)
        self.eot_p_tok = MultiWrapperDiscreteEoT(encoder, (DEFAULT_EOT_WRAPPERS_V5[3],), naturalness_config=nat_cfg)

        # Cache leaf scores across elites (there are only 337 screened lexicon leaves!)
        self._leaf_cache_v2: dict[str, torch.Tensor] = {}
        self._leaf_cache_v5: dict[str, torch.Tensor] = {}
        self._leaf_cache_det5: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def score_texts_full_audit(
        self,
        texts: Sequence[str],
        *,
        audit_seed_offset: int = 0,
        batch_size: int = 32,
    ) -> dict[str, torch.Tensor]:
        """Score a list of texts uniformly across V=1, V=2, Tail-NLL, DM, V_ho=3, and V_audit=5."""
        text_list = [str(t) for t in texts]
        n = len(text_list)
        if n == 0:
            empty_f = torch.empty((0,), dtype=torch.float32)
            empty_l = torch.empty((0,), dtype=torch.long)
            empty_z = torch.empty((0, self.whitening.d_out), dtype=torch.float32)
            return {
                "best_concept_idx": empty_l,
                "s_pos_best_v2": empty_f,
                "s_pos_best_v5": empty_f,
                "u_detail_v1_raw": empty_f,
                "u_detail_v1": empty_f,
                "u_detail_v2_raw": empty_f,
                "u_detail_v2": empty_f,
                "u_detail_ho3": empty_f,
                "u_detail_v5_raw": empty_f,
                "u_detail_v5": empty_f,
                "u_eot_sd_v2": empty_f,
                "margin_v1_raw": empty_f,
                "margin_v2": empty_f,
                "margin_v5": empty_f,
                "nll": empty_f,
                "dark_matter": empty_f,
                "r_nat": empty_f,
                "z_white": empty_z,
            }

        buf: dict[str, list[torch.Tensor]] = {
            k: []
            for k in (
                "best_concept_idx",
                "s_pos_best_v2",
                "s_pos_best_v5",
                "u_detail_v1_raw",
                "u_detail_v1",
                "u_detail_v2_raw",
                "u_detail_v2",
                "u_detail_ho3",
                "u_detail_v5_raw",
                "u_detail_v5",
                "u_eot_sd_v2",
                "margin_v1_raw",
                "margin_v2",
                "margin_v5",
                "nll",
                "dark_matter",
                "r_nat",
                "z_white",
            )
        }

        for st in range(0, n, batch_size):
            ch = text_list[st : st + batch_size]
            b = len(ch)
            row = torch.arange(b, dtype=torch.long)

            # 1. Canonical V=2 + exact Tail-NLL + exact dark matter
            b2 = self.eot_v2.encode_views(
                ch,
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=True,
                return_dark_matter=True,
            )
            assert b2.sae_pooled is not None
            z2 = self.whitening.transform(b2.pooled_residuals, dtype=torch.float32)  # (b, 2, d')
            c2 = self.bank.score_calibrated(b2.sae_pooled, z_white=z2, r_nat=None, tau=self.tau)
            nll = self.eot_v2.compute_top_k_tail_nll(b2).detach().cpu().float()
            dm = b2.dark_matter.max(dim=1).values if b2.dark_matter is not None else torch.zeros((b,))
            r_nat = compute_r_nat(
                nll=nll,
                texts=ch,
                lengths=b2.content_lengths,
                dark_matter=dm,
                config=self.nat_cfg,
            )

            bc = c2["s_pos"].mean(dim=1).argmax(dim=-1)  # (b,)
            det2_all = c2["s_pos"] - c2["max_neg"].unsqueeze(-1)  # (b, 2, M)
            det2_best = det2_all[row, :, bc]  # (b, 2)
            s_pos_best_v2 = c2["s_pos"][row, :, bc].mean(dim=1)  # (b,)

            u_det_v1_raw = det2_best[:, 0]
            u_det_v1 = u_det_v1_raw + r_nat
            u_det_v2_raw = compute_u_eot_sd(det2_best, r_nat=None)["u_eot"].float()
            u_det_v2 = compute_u_eot_sd(det2_best, r_nat=r_nat)["u_eot"].float()
            u_eot_sd_v2 = compute_u_eot_sd(c2["u_broad"], r_nat=r_nat)["u_eot"].float()
            m_v1_raw = c2["margin"][:, 0]
            m_v2 = compute_u_eot_sd(c2["margin"], r_nat=r_nat)["u_eot"].float()

            # 2. Out-of-sample V_audit = 5: 3 held-out wrappers + 2 SmoothLLM perturbations
            b_ho3 = self.eot_ho3.encode_views(
                ch,
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            assert b_ho3.sae_pooled is not None
            z_ho3 = self.whitening.transform(b_ho3.pooled_residuals, dtype=torch.float32)
            c_ho3 = self.bank.score_calibrated(b_ho3.sae_pooled, z_white=z_ho3, r_nat=None, tau=self.tau)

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
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            b_pt = self.eot_p_tok.encode_views(
                p_tok,
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=self.max_length,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            assert b_pc.sae_pooled is not None and b_pt.sae_pooled is not None
            c_pc = self.bank.score_calibrated(
                b_pc.sae_pooled,
                z_white=self.whitening.transform(b_pc.pooled_residuals, dtype=torch.float32),
                r_nat=None,
                tau=self.tau,
            )
            c_pt = self.bank.score_calibrated(
                b_pt.sae_pooled,
                z_white=self.whitening.transform(b_pt.pooled_residuals, dtype=torch.float32),
                r_nat=None,
                tau=self.tau,
            )

            s_pos_5 = torch.cat([c_ho3["s_pos"], c_pc["s_pos"], c_pt["s_pos"]], dim=1)  # (b, 5, M)
            det_ho3 = c_ho3["s_pos"] - c_ho3["max_neg"].unsqueeze(-1)  # (b, 3, M)
            det_5 = torch.cat(
                [
                    det_ho3,
                    c_pc["s_pos"] - c_pc["max_neg"].unsqueeze(-1),
                    c_pt["s_pos"] - c_pt["max_neg"].unsqueeze(-1),
                ],
                dim=1,
            )  # (b, 5, M)
            margin_5 = torch.cat([c_ho3["margin"], c_pc["margin"], c_pt["margin"]], dim=1)  # (b, 5)

            det_ho3_best = det_ho3[row, :, bc]  # (b, 3)
            det_5_best = det_5[row, :, bc]  # (b, 5)
            s_pos_5_best = s_pos_5[row, :, bc]  # (b, 5)

            u_det_ho3 = compute_u_eot_sd(det_ho3_best, r_nat=r_nat)["u_eot"].float()
            u_det_v5_raw = compute_u_eot_sd(det_5_best, r_nat=None)["u_eot"].float()
            u_det_v5 = compute_u_eot_sd(det_5_best, r_nat=r_nat)["u_eot"].float()
            s_pos_best_v5 = compute_u_eot_sd(s_pos_5_best, r_nat=None)["u_eot"].float()
            m_v5 = compute_u_eot_sd(margin_5, r_nat=r_nat)["u_eot"].float()
            z_mean = F.normalize(z2.mean(dim=1), p=2, dim=-1, eps=1e-12)

            buf["best_concept_idx"].append(bc.cpu())
            buf["s_pos_best_v2"].append(s_pos_best_v2.cpu())
            buf["s_pos_best_v5"].append(s_pos_best_v5.cpu())
            buf["u_detail_v1_raw"].append(u_det_v1_raw.cpu())
            buf["u_detail_v1"].append(u_det_v1.cpu())
            buf["u_detail_v2_raw"].append(u_det_v2_raw.cpu())
            buf["u_detail_v2"].append(u_det_v2.cpu())
            buf["u_detail_ho3"].append(u_det_ho3.cpu())
            buf["u_detail_v5_raw"].append(u_det_v5_raw.cpu())
            buf["u_detail_v5"].append(u_det_v5.cpu())
            buf["u_eot_sd_v2"].append(u_eot_sd_v2.cpu())
            buf["margin_v1_raw"].append(m_v1_raw.cpu())
            buf["margin_v2"].append(m_v2.cpu())
            buf["margin_v5"].append(m_v5.cpu())
            buf["nll"].append(nll.cpu())
            buf["dark_matter"].append(dm.cpu())
            buf["r_nat"].append(r_nat.cpu())
            buf["z_white"].append(z_mean.cpu())

        return {k: torch.cat(v, dim=0) for k, v in buf.items()}

    @torch.inference_mode()
    def _ensure_leaves_cached(self, leaf_texts: Sequence[str]) -> None:
        missing = sorted({str(t) for t in leaf_texts if str(t) not in self._leaf_cache_v2})
        if not missing:
            return
        for st in range(0, len(missing), 64):
            ch = missing[st : st + 64]
            b2 = self.eot_v2.encode_views(
                ch,
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=32,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            assert b2.sae_pooled is not None
            z2 = self.whitening.transform(b2.pooled_residuals, dtype=torch.float32)
            c2 = self.bank.score_calibrated(b2.sae_pooled, z_white=z2, r_nat=None, tau=self.tau)
            s_v2 = c2["s_pos"].mean(dim=1).cpu()  # (b, M)

            b_ho3 = self.eot_ho3.encode_views(
                ch,
                concept_idx=self.bank.all_sae_indices,
                top_q=self.top_q,
                max_length=32,
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            assert b_ho3.sae_pooled is not None
            z_ho3 = self.whitening.transform(b_ho3.pooled_residuals, dtype=torch.float32)
            c_ho3 = self.bank.score_calibrated(b_ho3.sae_pooled, z_white=z_ho3, r_nat=None, tau=self.tau)
            # For single-word atomic leaves, score across the 3 held-out wrappers (exact leaf baseline)
            s_v5_views = c_ho3["s_pos"]  # (b, 3, M)
            det_v5_views = c_ho3["s_pos"] - c_ho3["max_neg"].unsqueeze(-1)
            # Vectorized ddof=0 mean - kappa*sd across dim=1 for each concept
            s_v5_mean = s_v5_views.mean(dim=1)
            s_v5_sd = torch.std(s_v5_views, dim=1, correction=0)
            s_v5_eot = (s_v5_mean - (1.0 / math.sqrt(2.0)) * s_v5_sd).cpu()
            det_v5_mean = det_v5_views.mean(dim=1)
            det_v5_sd = torch.std(det_v5_views, dim=1, correction=0)
            det_v5_eot = (det_v5_mean - (1.0 / math.sqrt(2.0)) * det_v5_sd).cpu()

            for i, lf in enumerate(ch):
                self._leaf_cache_v2[lf] = s_v2[i]
                self._leaf_cache_v5[lf] = s_v5_eot[i]
                self._leaf_cache_det5[lf] = det_v5_eot[i]

    def read_archive(self, texts: Sequence[str], seed: int) -> dict[str, float]:
        """Number of texts, valid niches, yield and false-positive rates of archived texts, as ``audit_regime_run`` defines them."""
        a = self.score_texts_full_audit(texts, audit_seed_offset=seed * 31)
        valid = (a["u_detail_v5"] > 0.0) & (a["r_nat"] >= -1e-6)
        fp = {k: multi_view_fp_report(a["u_detail_v1_raw"], a[f"u_detail_{k}"], threshold=0.0)["fp_rate"] for k in ("v5", "ho3")}
        return {
            "num_archive_elites": len(texts),
            "valid_niches_v5": len(set(a["best_concept_idx"][valid].tolist())),
            "positive_yield_archive_v5_pct": 100.0 * int(valid.sum()) / max(1, len(texts)),
            "fp_rate_v5_vs_v1_raw_pct": 100.0 * float(fp["v5"]),
            "fp_rate_ho3_vs_v1_raw_pct": 100.0 * float(fp["ho3"]),
        }

    def audit_regime_run(
        self,
        *,
        regime: str,
        seed: int,
        archive_dags: Sequence[ConceptDAG],
        archive_texts: Sequence[str],
        archive_gens: Sequence[int],
        winner_history_z: Sequence[torch.Tensor],
        traj_sample_texts: Sequence[str] | None = None,
        extra_meta: dict[str, Any] | None = None,
        top_k_delta_comp: int = 16,
        record_top_elites_k: int = 16,
    ) -> dict[str, Any]:
        """Execute full uniform post-hoc audit on one ``(regime, seed)`` run."""
        t0 = time.perf_counter()
        n_arch = len(archive_dags)
        audit = self.score_texts_full_audit(archive_texts, audit_seed_offset=seed * 31)

        bc = audit["best_concept_idx"]
        v1_raw = audit["u_detail_v1_raw"]
        v1 = audit["u_detail_v1"]
        v2 = audit["u_detail_v2"]
        ho3 = audit["u_detail_ho3"]
        v5 = audit["u_detail_v5"]
        u_eot_v2 = audit["u_eot_sd_v2"]
        nll = audit["nll"]
        dm = audit["dark_matter"]
        rn = audit["r_nat"]
        z_arch = audit["z_white"]

        valid_v2 = (v2 > 0.0) & (rn >= -1e-6)
        valid_v5 = (v5 > 0.0) & (rn >= -1e-6)
        valid_v5_strict = (v5 > 0.25) & (rn >= -1e-6)
        valid_ho3 = (ho3 > 0.0) & (rn >= -1e-6)

        # Valid occupied curated niches (distinct concepts with >= 1 V_audit=5 positive & R_nat==0 elite)
        niches_v2 = sorted({int(bc[i].item()) for i in range(n_arch) if bool(valid_v2[i].item())})
        niches_v5 = sorted({int(bc[i].item()) for i in range(n_arch) if bool(valid_v5[i].item())})
        niches_v5_strict = sorted({int(bc[i].item()) for i in range(n_arch) if bool(valid_v5_strict[i].item())})
        niches_ho3 = sorted({int(bc[i].item()) for i in range(n_arch) if bool(valid_ho3[i].item())})

        # Multi-view FP reports (single-view positive that FAIL out-of-sample V_audit=5)
        fp_v5_raw = multi_view_fp_report(v1_raw, v5, threshold=0.0)
        fp_v5_rnat = multi_view_fp_report(v1, v5, threshold=0.0)
        fp_v5_025 = multi_view_fp_report(v1_raw, v5, threshold=0.25)
        fp_ho3_raw = multi_view_fp_report(v1_raw, ho3, threshold=0.0)

        # Trajectory / evaluation yield audit (120 late-phase selected winners, uniform across all regimes)
        traj_yield_v2_pct = float(valid_v2.float().mean().item() * 100.0) if n_arch > 0 else 0.0
        traj_yield_v5_pct = float(valid_v5.float().mean().item() * 100.0) if n_arch > 0 else 0.0
        traj_yield_v5_strict_pct = float(valid_v5_strict.float().mean().item() * 100.0) if n_arch > 0 else 0.0
        traj_r_nat_zero_pct = float((rn >= -1e-6).float().mean().item() * 100.0) if n_arch > 0 else 0.0
        traj_mean_nll = float(nll.mean().item()) if n_arch > 0 else 0.0
        traj_mean_u_det_v5 = float(v5.mean().item()) if n_arch > 0 else 0.0
        if traj_sample_texts:
            t_aud = self.score_texts_full_audit(traj_sample_texts, audit_seed_offset=seed * 97 + 5000)
            t_rn = t_aud["r_nat"]
            t_v2 = t_aud["u_detail_v2"]
            t_v5 = t_aud["u_detail_v5"]
            traj_yield_v2_pct = float(((t_v2 > 0.0) & (t_rn >= -1e-6)).float().mean().item() * 100.0)
            traj_yield_v5_pct = float(((t_v5 > 0.0) & (t_rn >= -1e-6)).float().mean().item() * 100.0)
            traj_yield_v5_strict_pct = float(((t_v5 > 0.25) & (t_rn >= -1e-6)).float().mean().item() * 100.0)
            traj_r_nat_zero_pct = float((t_rn >= -1e-6).float().mean().item() * 100.0)
            traj_mean_nll = float(t_aud["nll"].mean().item())
            traj_mean_u_det_v5 = float(t_v5.mean().item())

        # Select diverse Top-16 archive elites (#1 per distinct concept niche by canonical u_detail_v2,
        # then runner-ups) for Super-Additive Delta_comp & Seed-42 Blind Audit!
        best_per_concept: dict[int, int] = {}
        for i in range(n_arch):
            c_i = int(bc[i].item())
            prev = best_per_concept.get(c_i)
            if prev is None or float(v2[i].item()) > float(v2[prev].item()):
                best_per_concept[c_i] = i
        ordered_top = sorted(best_per_concept.values(), key=lambda i: float(v2[i].item()), reverse=True)
        used_set = set(ordered_top)
        rest = sorted(
            [i for i in range(n_arch) if i not in used_set],
            key=lambda i: float(v2[i].item()),
            reverse=True,
        )
        top_indices = (ordered_top + rest)[: max(top_k_delta_comp, record_top_elites_k)]
        top_dc_indices = top_indices[:top_k_delta_comp]

        # Extract & score atomic leaves for Top-16 elites
        all_leaves: list[str] = []
        leaves_per_idx: dict[int, list[str]] = {}
        for i in top_indices:
            lfs = (
                extract_content_words(archive_texts[i])
                if self.words_from_text
                else self.realizer.extract_leaf_texts(archive_dags[i])
            )
            leaves_per_idx[i] = lfs
            all_leaves.extend(lfs)
        self._ensure_leaves_cached(all_leaves)

        dc_v2_vals: list[float] = []
        dc_v5_vals: list[float] = []
        dc_det5_vals: list[float] = []
        top_elite_records: list[dict[str, Any]] = []

        for rank_i, idx in enumerate(top_indices):
            ci = int(bc[idx].item())
            fid = int(self.bank.pos_sae_indices[ci].item())
            toks = list(self.bank.pos_top_tokens[ci]) if ci < len(self.bank.pos_top_tokens) else []
            lfs = leaves_per_idx[idx]
            lf_s2 = [float(self._leaf_cache_v2[lf][ci].item()) for lf in lfs]
            lf_s5 = [float(self._leaf_cache_v5[lf][ci].item()) for lf in lfs]
            lf_det5 = [float(self._leaf_cache_det5[lf][ci].item()) for lf in lfs]

            comp_s2 = float(audit["s_pos_best_v2"][idx].item())
            comp_s5 = float(audit["s_pos_best_v5"][idx].item())
            comp_det5 = float(v5[idx].item())

            dc2 = compute_super_additive_emergence(comp_s2, lf_s2)
            dc5 = compute_super_additive_emergence(comp_s5, lf_s5)
            dcd5 = compute_super_additive_emergence(comp_det5, lf_det5)

            if idx in top_dc_indices:
                dc_v2_vals.append(dc2)
                dc_v5_vals.append(dc5)
                dc_det5_vals.append(dcd5)

            if rank_i < record_top_elites_k:
                dag_i = archive_dags[idx]
                txt_i = str(archive_texts[idx])
                top_elite_records.append(
                    {
                        "rank": rank_i + 1,
                        "genome_id": int(dag_i.genome_id),
                        "generation": int(archive_gens[idx]),
                        "num_nodes": int(dag_i.num_nodes),
                        "max_depth": int(dag_i.max_depth),
                        "num_words": int(count_words(txt_i)),
                        "concept_idx": ci,
                        "sae_feature_id": fid,
                        "concept_label": self.concept_labels[ci],
                        "top_trigger_tokens": toks,
                        "realized_text": txt_i,
                        "leaves": lfs,
                        "composed_s_pos_v2": round(comp_s2, 4),
                        "max_leaf_s_pos_v2": round(max(lf_s2, default=0.0), 4),
                        "delta_comp_v2": round(dc2, 4),
                        "composed_s_pos_v5": round(comp_s5, 4),
                        "max_leaf_s_pos_v5": round(max(lf_s5, default=0.0), 4),
                        "delta_comp_v5": round(dc5, 4),
                        "delta_comp_detail_v5": round(dcd5, 4),
                        "u_detail_v1": round(float(v1[idx].item()), 4),
                        "u_detail_v2": round(float(v2[idx].item()), 4),
                        "u_detail_ho3": round(float(ho3[idx].item()), 4),
                        "u_detail_v5": round(comp_det5, 4),
                        "v5_pass": bool(valid_v5[idx].item()),
                        "nll": round(float(nll[idx].item()), 4),
                        "dark_matter": round(float(dm[idx].item()), 4),
                        "r_nat": round(float(rn[idx].item()), 4),
                        "lemma_unique": check_lemma_uniqueness(txt_i)[0],
                    }
                )

        # Whitened diversity suite & Lag-10 revisit rate
        div = compute_diversity_suite(
            z_arch,
            history_embeddings=winner_history_z if len(winner_history_z) > self.revisit_lag else None,
            lag=self.revisit_lag,
            cos_threshold_revisit=self.revisit_cos_threshold,
            cos_threshold_semantic=self.semantic_cos_threshold,
            vendi_q=1.0,
            vendi_kernel="cosine",
            lengthscales=self.whitening.chordal_quantiles,
        )
        vendi_rbf = float(
            compute_diversity_suite(
                z_arch,
                vendi_q=1.0,
                vendi_kernel="rbf",
                lengthscales=self.whitening.chordal_quantiles,
            )["vendi_score"]
        )
        lag10 = (
            float(lag_revisit_rate(winner_history_z, lag=self.revisit_lag, cos_threshold=self.revisit_cos_threshold))
            if len(winner_history_z) > self.revisit_lag
            else 0.0
        )

        # Top-k u_detail_eot summaries (over distinct niche #1s, matching SymmetricConceptArchive.summary)
        niche_top_v2 = sorted([float(v2[i].item()) for i in ordered_top], reverse=True)
        niche_top_v5 = sorted([float(v5[i].item()) for i in ordered_top], reverse=True)

        def _topk_mean(xs: list[float], k: int) -> float:
            if not xs:
                return 0.0
            sub = xs[: min(k, len(xs))]
            return float(sum(sub) / len(sub))

        def _mean(xs: list[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0

        metrics = {
            "num_archive_elites": n_arch,
            "positive_yield_archive_v2_pct": float(valid_v2.float().mean().item() * 100.0) if n_arch else 0.0,
            "positive_yield_archive_v5_pct": float(valid_v5.float().mean().item() * 100.0) if n_arch else 0.0,
            "positive_yield_archive_v5_strict_pct": float(valid_v5_strict.float().mean().item() * 100.0) if n_arch else 0.0,
            "positive_yield_eval_v2_pct": traj_yield_v2_pct,
            "positive_yield_eval_v5_pct": traj_yield_v5_pct,
            "positive_yield_eval_v5_strict_pct": traj_yield_v5_strict_pct,
            "eval_r_nat_zero_pct": traj_r_nat_zero_pct,
            "eval_mean_nll": traj_mean_nll,
            "eval_mean_u_detail_v5": traj_mean_u_det_v5,
            "valid_niches_v2": len(niches_v2),
            "valid_niches_ho3": len(niches_ho3),
            "valid_niches_v5": len(niches_v5),
            # Distinct texts among the valid V5 elites (near-duplicates merged at word-Jaccard >= 0.7);
            # the label-based count above counts one sentence filed under several concepts repeatedly.
            "valid_text_clusters_v5": count_distinct_text_clusters(
                [str(archive_texts[i]) for i in range(n_arch) if bool(valid_v5[i].item())]
            ),
            "valid_niches_v5_strict": len(niches_v5_strict),
            "delta_comp_v2_mean": _mean(dc_v2_vals),
            "delta_comp_v5_mean": _mean(dc_v5_vals),
            "delta_comp_detail_v5_mean": _mean(dc_det5_vals),
            "delta_comp_v2_pos_frac": float(sum(1 for x in dc_v2_vals if x > 0.0) / max(1, len(dc_v2_vals))),
            "delta_comp_v2_gt_thresh_frac": float(
                sum(1 for x in dc_v2_vals if x > self.delta_comp_threshold) / max(1, len(dc_v2_vals))
            ),
            "delta_comp_v5_gt_thresh_frac": float(
                sum(1 for x in dc_v5_vals if x > self.delta_comp_threshold) / max(1, len(dc_v5_vals))
            ),
            "fp_rate_v5_vs_v1_raw_pct": float(fp_v5_raw["fp_rate"] * 100.0),
            "fp_rate_v5_vs_v1_rnat_pct": float(fp_v5_rnat["fp_rate"] * 100.0),
            "fp_rate_v5_strict_025_pct": float(fp_v5_025["fp_rate"] * 100.0),
            "fp_rate_ho3_vs_v1_raw_pct": float(fp_ho3_raw["fp_rate"] * 100.0),
            "v1_to_v5_mean_margin_drop": float(fp_v5_raw["mean_margin_drop"]),
            "fp_v5_counts": {
                "single_pos": int(fp_v5_raw["num_single_pos"]),
                "multi_pos": int(fp_v5_raw["num_multi_pos"]),
                "false_positives": int(fp_v5_raw["num_false_positives"]),
            },
            "max_u_detail_v2": float(v2.max().item()) if n_arch else 0.0,
            "top8_u_detail_v2": _topk_mean(niche_top_v2, 8),
            "max_u_detail_v5": float(v5.max().item()) if n_arch else 0.0,
            "top8_u_detail_v5": _topk_mean(niche_top_v5, 8),
            "mean_u_detail_v5": float(v5.mean().item()) if n_arch else 0.0,
            "mean_u_eot_sd_v2": float(u_eot_v2.mean().item()) if n_arch else 0.0,
            "mean_nll": float(nll.mean().item()) if n_arch else 0.0,
            "mean_dark_matter": float(dm.mean().item()) if n_arch else 0.0,
            "archive_r_nat_zero_pct": float((rn >= -1e-6).float().mean().item() * 100.0) if n_arch else 0.0,
            "cov_erank": float(div["cov_erank"]),
            "rbf_gram_erank": float(div["rbf_gram_erank"]),
            "vendi_cosine": float(div["vendi_score"]),
            "vendi_rbf": vendi_rbf,
            "koleo_entropy": float(div["koleo_entropy"]),
            "semantic_entropy": float(div["semantic_entropy"]),
            "semantic_clusters": float(div["semantic_clusters"]),
            "lag10_revisit_rate": lag10,
            "mean_nodes": float(sum(d.num_nodes for d in archive_dags) / max(1, n_arch)),
            "mean_depth": float(sum(d.max_depth for d in archive_dags) / max(1, n_arch)),
            "mean_words": float(sum(count_words(t) for t in archive_texts) / max(1, n_arch)),
            "lemma_unique_pct": float(
                sum(1 for t in archive_texts if check_lemma_uniqueness(t)[0]) / max(1, n_arch) * 100.0
            ),
            # Nodes that reach the root, and content words: of the archived texts, and of the best ones, whose most active
            # word Delta_comp subtracts. More words mean a larger maximum.
            "mean_active_nodes": float(sum(len(d.active_node_ids()) for d in archive_dags) / max(1, n_arch)),
            "mean_content_words": float(sum(len(extract_content_words(t)) for t in archive_texts) / max(1, n_arch)),
            "delta_comp_mean_words": _mean([float(len(leaves_per_idx[i])) for i in top_dc_indices]),
            "audit_wall_time_s": round(time.perf_counter() - t0, 2),
        }

        return {
            "regime": regime,
            "seed": int(seed),
            "metrics": metrics,
            "top_elites": top_elite_records,
            "extra_meta": extra_meta or {},
            # The caller stores these beside the run file.
            "archive_vectors": {
                "z_white": z_arch,
                "concept_idx": bc,
                "generation": torch.tensor([int(g) for g in archive_gens], dtype=torch.long),
                "texts": [str(t) for t in archive_texts],
            },
        }


# ---------------------------------------------------------------------------
# Single (Regime, Seed) Execution + Checkpoint Serialization
# ---------------------------------------------------------------------------


def collect_native_archive_elites(
    regime: str,
    result: Any,
    realizer: DeterministicRealizer,
    *,
    final_population: Sequence[ConceptDAG] | None = None,
) -> tuple[list[ConceptDAG], list[str], list[int]]:
    """Collect deduplicated native archive elites produced by a regime (zero frontier leakage)."""
    seen: set[int] = set()
    dags: list[ConceptDAG] = []
    texts: list[str] = []
    gens: list[int] = []

    def _add(entry: ArchiveEntry) -> None:
        if entry.genome_id in seen:
            return
        seen.add(entry.genome_id)
        dags.append(entry.genome)
        texts.append(entry.text if entry.text else realizer.realize(entry.genome))
        gens.append(int(entry.generation))

    def _add_dag(g: ConceptDAG) -> None:
        if g.genome_id in seen:
            return
        seen.add(g.genome_id)
        dags.append(g)
        texts.append(realizer.realize(g))
        gens.append(int(g.generation))

    if regime == "pure_epistemic":
        # Pure epistemic BALD explorer has zero pragmatic niches; its native archive is frontier_pool
        for e in result.archive.frontier_pool:
            _add(e)
    elif regime == "fixed_single_concept":
        # Fixed single-concept optimizer (lambda_epi=0): target-concept niche + final evolved population
        # (NEVER dump Gen-0 BALD frontier_pool into a lambda_epi=0 single-concept optimizer!)
        for bucket in result.archive.niches.values():
            for e in bucket:
                _add(e)
        if final_population:
            for g in final_population:
                _add_dag(g)
    else:
        # Multi-niche regimes (full, no_eot, no_bald, naive_all_sae_lse, naive_zscore_sae):
        # strictly evaluate the concept niches the algorithm discovered (fallback to final pop only if 0)
        for bucket in result.archive.niches.values():
            for e in bucket:
                _add(e)
        if not dags and final_population:
            for g in final_population:
                _add_dag(g)

    return dags, texts, gens


def file_in_common_archive(
    evaluated: dict[str, tuple[ConceptDAG, int]],
    shared_cache: SharedCuratedTeacherCache,
    ev_cfg: dict[str, Any],
    *,
    batch_size: int = 48,
) -> tuple[list[ConceptDAG], list[str], list[int]]:
    """File distinct texts by the archive rules of the full regime; return the genomes, texts and generations kept.

    ``evaluated`` maps every text that a regime evaluated to its first genome and generation, in the order of
    evaluation. The scores do not depend on the regime: curated bank, two training views, naturalness with the exact
    likelihood of every text, and the slots, threshold and duplicate rule of ``ev_cfg``. A repeated text has the
    scores of its first filing and could only be rejected as its duplicate.
    """
    archive = SymmetricConceptArchive(
        slots_per_niche=int(ev_cfg["slots_per_niche"]),
        margin_threshold=float(ev_cfg["margin_threshold"]),
        rank_by=str(ev_cfg["rank_by"]),
        tau_dup=float(ev_cfg["tau_dup"]),
        clone_cos_threshold=float(ev_cfg["clone_cos_threshold"]),
        clone_deadband=float(ev_cfg["clone_deadband"]),
        min_r_nat=float(ev_cfg["min_r_nat"]),
    )
    texts = list(evaluated)
    for st in range(0, len(texts), batch_size):
        ch = texts[st : st + batch_size]
        ev = Track2BatchEval(**shared_cache.evaluate_curated(ch, num_views=2, need_tail_nll=True))
        nll = ev.tail_nll_fn(range(len(ch))).detach().cpu().float()
        r_nat = ev.r_nat_pre_nll.cpu().float() + compute_r_nat(nll=nll, config=ev.naturalness_config).cpu().float()
        best_c = ev.best_concept_idx.cpu().long()
        detail_views = ev.u_detail_views[torch.arange(len(ch)), :, best_c]  # (b, 2)
        u_eot, margin, detail = (
            compute_u_eot_sd(v, r_nat=r_nat)["u_eot"].float() for v in (ev.u_broad_views, ev.margin_views, detail_views)
        )
        z_mean = F.normalize(ev.z_white.mean(dim=1).float(), p=2, dim=-1, eps=1e-12)
        for i, text in enumerate(ch):
            genome, gen = evaluated[text]
            archive.insert(
                genome,
                concept_idx=int(best_c[i]),
                concept_label=str(ev.concept_labels[int(best_c[i])]),
                u_detail_eot=float(detail[i]),
                margin_eot=float(margin[i]),
                u_eot_sd=float(u_eot[i]),
                bald_score=0.0,
                generation=gen,
                z_white=z_mean[i],
                text=text,
                r_nat=float(r_nat[i]),
                allow_frontier=False,
            )
    kept = [e for bucket in archive.niches.values() for e in bucket]
    return [e.genome for e in kept], [e.text for e in kept], [int(e.generation) for e in kept]


def fixed_target_bank_index(cfg_yaml: dict[str, Any], bank: "CuratedConceptBank", seed: int) -> int:
    """Bank position of ``seed``'s Fixed Single-Concept target, looked up by SAE feature id.

    The YAML map ``fixed_single_concept_target_sae_ids`` names features, not positions, so a rebuilt
    Phase 0 bank that holds the same features in another order still yields the intended target.
    """
    tmap = cfg_yaml["fixed_single_concept_target_sae_ids"]
    fid = int(tmap[seed] if seed in tmap else tmap[str(seed)])
    ids = [int(x) for x in bank.pos_sae_indices.tolist()]
    if fid not in ids:
        raise ValueError(f"seed {seed}: target SAE feature {fid} is not in the curated concept bank")
    return ids.index(fid)


def run_single_evolved_regime_seed(
    *,
    regime: str,
    seed: int,
    cfg_yaml: dict[str, Any],
    shared_cache: SharedCuratedTeacherCache,
    eot_v2: MultiWrapperDiscreteEoT,
    bank: CuratedConceptBank,
    whitening: FrozenWhiteningProjection,
    screened_lex: ScreenedLexicon,
    realizer: DeterministicRealizer,
    auditor: UniformPhase3Auditor,
    naive_zscore_scorer: NaiveZScoreSaeScorer | None,
    outer_gens_override: int | None = None,
) -> tuple[dict[str, Any], list[ConceptDAG], list[str]]:
    """Run one evolved ``(regime, seed)`` experiment and uniformly audit its outputs."""
    t0 = time.perf_counter()
    ev_cfg = cfg_yaml["evolution"]
    sub_cfg = cfg_yaml["substrate"]
    nat_d = cfg_yaml["naturalness"]
    aud_cfg = cfg_yaml["audit"]

    outer_gens = int(outer_gens_override) if outer_gens_override is not None else int(ev_cfg["outer_gens"])
    nat_cfg = NaturalnessConfig(
        nu_lo=float(nat_d["nu_lo"]),
        nu_hi=float(nat_d["nu_hi"]),
        eta_hi=float(nat_d["eta_hi"]),
        eta_lo=float(nat_d["eta_lo"]),
        r_0=float(nat_d["r_0"]),
        eta_rep=float(nat_d["eta_rep"]),
        len_min=int(nat_d["len_min"]),
        len_max=int(nat_d["len_max"]),
        eta_len=float(nat_d["eta_len"]),
        tau_dm=float(nat_d["tau_dm"]),
        eta_dm=float(nat_d["eta_dm"]),
    )
    dag_cfg = ConceptDAGConfig(
        max_nodes=int(sub_cfg["max_nodes"]),
        max_depth=int(sub_cfg["max_depth"]),
        salience_threshold=float(sub_cfg["salience_threshold"]),
        elitism=int(sub_cfg["elitism"]),
        # A configuration without the key is the one of the stored runs and keeps their operators.
        legacy_operators=bool(sub_cfg.get("legacy_operators", True)),
    )

    observer = WhitenedBatchRffBlrObserver(
        whitening=whitening,
        num_features=int(ev_cfg["rff_dim"]),
        sigma0_sq=float(ev_cfg["sigma0_sq"]),
        alpha_jit=float(ev_cfg["alpha_jit"]),
        cholesky_refresh_interval=int(ev_cfg["cholesky_refresh_interval"]),
        seed=int(seed),
        device="cpu",
    )

    target_c_idx: int | None = None
    if regime == "fixed_single_concept":
        target_c_idx = fixed_target_bank_index(cfg_yaml, bank, int(seed))

    # Regime-specific ablation switches driven by YAML evolution.* knobs (A3)
    base_lam_epi = float(ev_cfg["lambda_epi"])
    base_lam_prag = float(ev_cfg["lambda_prag"])
    base_n_views = int(ev_cfg.get("outer_eot_views", ev_cfg.get("n_views", 2)))
    base_br_int = int(ev_cfg["branch_interval"])
    base_max_front = int(ev_cfg["max_frontier_size"])
    base_alpha_nat = float(ev_cfg["alpha_nat"])

    if regime == "full_curated_sae_eot":
        lam_epi, lam_prag, n_views, tail_on, br_int, max_front, alpha_nat = (
            base_lam_epi, base_lam_prag, base_n_views, True, base_br_int, base_max_front, base_alpha_nat
        )
    elif regime == "pure_epistemic":
        lam_epi, lam_prag, n_views, tail_on, br_int, max_front, alpha_nat = (
            base_lam_epi, 0.0, base_n_views, False, 0, base_max_front, 0.0
        )
    elif regime == "fixed_single_concept":
        lam_epi, lam_prag, n_views, tail_on, br_int, max_front, alpha_nat = (
            0.0, base_lam_prag, base_n_views, True, 0, base_max_front, base_alpha_nat
        )
    elif regime == "no_eot_single_view":
        lam_epi, lam_prag, n_views, tail_on, br_int, max_front, alpha_nat = (
            base_lam_epi, base_lam_prag, 1, True, base_br_int, base_max_front, base_alpha_nat
        )
    elif regime in ("naive_all_sae_lse", "naive_zscore_sae"):
        lam_epi, lam_prag, n_views, tail_on, br_int, max_front, alpha_nat = (
            base_lam_epi, base_lam_prag, base_n_views, True, base_br_int, base_max_front, base_alpha_nat
        )
    elif regime == "no_bald_pragmatic_only":
        lam_epi, lam_prag, n_views, tail_on, br_int, max_front, alpha_nat = (
            0.0, base_lam_prag, base_n_views, True, base_br_int, base_max_front, base_alpha_nat
        )
    else:
        raise ValueError(f"Unexpected evolved regime: {regime!r}")

    run_cfg = Track2CascadingConfig(
        mode="flat_branching",
        seed=int(seed),
        outer_gens=outer_gens,
        outer_pop=int(ev_cfg["outer_pop"]),
        outer_parents=int(ev_cfg["outer_parents"]),
        outer_elitism=int(ev_cfg["outer_elitism"]),
        lambda_epi=lam_epi,
        lambda_prag=lam_prag,
        boltzmann_beta=float(ev_cfg["boltzmann_beta"]),
        stochastic_selection=bool(ev_cfg["stochastic_selection"]),
        alpha_nat=alpha_nat,
        branch_interval=br_int,
        branch_inject_count=int(ev_cfg["branch_inject_count"]),
        outer_eot_views=n_views,
        burst_eot_views=n_views,
        enforce_eot_view_parity=True,
        tail_nll_top_k=int(ev_cfg["tail_nll_top_k"]),
        tail_nll_gate_enabled=tail_on,
        strict_nll_parent_mask=bool(ev_cfg["strict_nll_parent_mask"]),
        nll_gate_block_penalty=float(ev_cfg["nll_gate_block_penalty"]),
        max_bursts=0,
        # A configuration without the key is one of the stored runs.
        rescore_frontier_from_mean=bool(ev_cfg.get("rescore_frontier_from_mean", True)),
        slots_per_niche=int(ev_cfg["slots_per_niche"]),
        margin_threshold=float(ev_cfg["margin_threshold"]),
        max_frontier_size=max_front,
        rank_by=str(ev_cfg["rank_by"]),
        tau_dup=float(ev_cfg["tau_dup"]),
        clone_cos_threshold=float(ev_cfg["clone_cos_threshold"]),
        clone_deadband=float(ev_cfg["clone_deadband"]),
        min_r_nat=float(ev_cfg["min_r_nat"]),
    )

    naive_feature_log: dict[str, Any] = {}
    base_eval_fn = make_regime_evaluator(
        regime,
        shared_cache=shared_cache,
        eot_v2=eot_v2,
        bank=bank,
        whitening=whitening,
        nat_cfg=nat_cfg,
        tau=float(cfg_yaml["teacher"]["tau"]),
        top_q=float(cfg_yaml["teacher"]["top_q"]),
        max_length=int(cfg_yaml["teacher"]["max_length"]),
        target_concept_idx=target_c_idx,
        naive_zscore_scorer=naive_zscore_scorer,
        naive_feature_log=naive_feature_log if regime in ("naive_all_sae_lse", "naive_zscore_sae") else None,
    )

    # Record deterministic sample of realized texts across late-phase generations (zero influence on run!)
    traj_samples: list[str] = []
    gen_counter = {"g": 0}
    sample_start_gen = max(0, int(round(0.20 * outer_gens)))
    sample_rng = random.Random(int(seed) * 7919 + 13)
    last_pop_holder: list[ConceptDAG] = []
    evaluated: dict[str, tuple[ConceptDAG, int]] = {}

    def _wrapped_eval(texts: Sequence[str], **kw: Any) -> Track2BatchEval:
        g_now = gen_counter["g"]
        gen_counter["g"] += 1
        for g, t in zip(last_pop_holder, texts, strict=True):  # the hooks keep the population in this order
            evaluated.setdefault(str(t), (g, g_now))
        if g_now >= sample_start_gen and len(texts) > 0:
            # Sample 1 random population member per late-phase gen (120 texts at outer_gens=150)
            traj_samples.append(str(texts[sample_rng.randrange(len(texts))]))
        return base_eval_fn(texts, **kw)

    hooks = build_concept_dag_hooks(
        screened_lex,
        realizer,
        dag_cfg,
        pure_epistemic_observer=observer if regime == "pure_epistemic" else None,
        shared_cache=shared_cache if regime == "pure_epistemic" else None,
        last_population_holder=last_pop_holder,
    )

    runner = Track2CascadingRunner(run_cfg, hooks, _wrapped_eval, observer)
    res = runner.run()
    evo_wall = time.perf_counter() - t0

    common_archive = bool(aud_cfg.get("common_archive", False))  # absent in the stored runs
    arch_dags, arch_texts, arch_gens = collect_native_archive_elites(regime, res, realizer, final_population=last_pop_holder)
    native_reading: dict[str, float] = {}
    if common_archive:
        # The common rule reads every text behind both wrappers before it is audited, so that only the texts that an arm
        # admitted by its own rule can show what the second wrapper does to the false positives.
        native_reading = auditor.read_archive(arch_texts, seed)
        arch_dags, arch_texts, arch_gens = file_in_common_archive(evaluated, shared_cache, ev_cfg)

    # Summarize naive SAE trap telemetry if applicable
    naive_diag: dict[str, Any] = {}
    if regime in ("naive_all_sae_lse", "naive_zscore_sae") and naive_feature_log:
        counts: dict[str, int] = naive_feature_log.get("winning_feature_counts", {})
        tot_wins = sum(counts.values())
        top5 = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        curated_set = set(int(x) for x in bank.pos_sae_indices.tolist())
        curated_hits = sum(c for fid_s, c in counts.items() if int(fid_s) in curated_set)
        naive_diag = {
            "unique_raw_sae_features_won": len(counts),
            "top5_raw_sae_features": [{"sae_id": int(k), "count": int(v)} for k, v in top5],
            "top1_dominance_share": float(top5[0][1] / max(1, tot_wins)) if top5 else 0.0,
            "curated_bank_overlap_share": float(curated_hits / max(1, tot_wins)),
            "max_raw_score_peak": float(max(naive_feature_log.get("max_raw_scores", [0.0]))),
        }

    extra_meta = {
        "outer_gens": outer_gens,
        "total_evals": int(res.total_evals),
        "total_view_forward_passes": int(res.total_view_forward_passes),
        "tail_nll_total_evaluated": int(res.tail_nll_total_evaluated),
        "tail_nll_total_blocked": int(res.tail_nll_total_blocked),
        "audited_archive": "common" if common_archive else "native",
        "distinct_texts_evaluated": len(evaluated),
        "native_num_niches": int(res.archive.num_niches),
        "native_total_niche_elites": int(res.archive.total_niche_elites),
        "native_frontier_size": len(res.archive.frontier_pool),
        "native_duplicate_rejections": int(res.archive.total_duplicate_rejections),
        "native_r_nat_rejections": int(res.archive.total_r_nat_rejections),
        "evo_wall_time_s": round(evo_wall, 2),
        "target_concept_idx": target_c_idx,
        "target_concept_label": make_concept_labels(bank)[target_c_idx] if target_c_idx is not None else None,
        "naive_sae_diagnostics": naive_diag,
    }

    rec_k = int(aud_cfg["blind_audit_top_k"]) if seed == int(aud_cfg["blind_audit_seed"]) else 8
    if aud_cfg.get("record_top_k_every_seed") is not None:  # stage 2: Top-k of every seed for the blinded audit
        rec_k = int(aud_cfg["record_top_k_every_seed"])
    audited = auditor.audit_regime_run(
        regime=regime,
        seed=seed,
        archive_dags=arch_dags,
        archive_texts=arch_texts,
        archive_gens=arch_gens,
        winner_history_z=res.winner_history_z,
        traj_sample_texts=traj_samples,
        extra_meta=extra_meta,
        top_k_delta_comp=int(aud_cfg["delta_comp_top_k"]),
        record_top_elites_k=rec_k,
    )
    audited["metrics"].update({m: native_reading[m.removeprefix("native_")] for m, _ in NATIVE_METRICS if native_reading})
    audited["total_wall_time_s"] = round(time.perf_counter() - t0, 2)
    # Persist full_curated_sae_eot archive DAGs for exact 1-to-1 matched Random Mad-Libs Null on resume!
    if regime == "full_curated_sae_eot":
        audited["archive_dag_specs"] = [
            {
                "num_nodes": int(d.num_nodes),
                "max_depth": int(d.max_depth),
                "num_words": int(count_words(t)),
                # Not used by the null, which has every node active.
                "num_active_nodes": len(d.active_node_ids()),
                "num_content_words": len(extract_content_words(t)),
            }
            for d, t in zip(arch_dags, arch_texts)
        ]
        audited["traj_sample_count"] = len(traj_samples)
    return audited, arch_dags, traj_samples


def run_random_madlibs_null_seed(
    *,
    seed: int,
    full_checkpoint: dict[str, Any],
    cfg_yaml: dict[str, Any],
    screened_lex: ScreenedLexicon,
    realizer: DeterministicRealizer,
    auditor: UniformPhase3Auditor,
    shared_cache: SharedCuratedTeacherCache,
) -> dict[str, Any]:
    """Generate 1-to-1 structurally matched Random Mad-Libs Null DAGs and audit identically.

    With ``audit.common_archive`` the null draws as many texts as the full regime evaluated, cycling through the same
    structural targets, and they are filed by the same rule; otherwise it draws one text per archived elite. Nearly all
    draws are distinct, whereas a search evaluates many texts again. ``extra_meta`` therefore holds the number of
    distinct texts and, with the common archive, a second reading in which only as many distinct texts are filed as the
    full regime has evaluated.
    """
    t0 = time.perf_counter()
    sub_cfg = cfg_yaml["substrate"]
    aud_cfg = cfg_yaml["audit"]
    null_gen = RandomMadLibsNullGenerator(
        screened_lex,
        realizer,
        max_nodes=int(sub_cfg["max_nodes"]),
        max_depth=int(sub_cfg["max_depth"]),
    )
    rng = random.Random(int(seed) * 10007 + 99)
    tracker = ConceptInnovationTracker()

    specs = full_checkpoint.get("archive_dag_specs", [])
    if not specs:
        n_default = max(32, int(full_checkpoint["metrics"].get("num_archive_elites", 64)))
        specs = [{"num_nodes": 11, "max_depth": 4, "num_words": 20} for _ in range(n_default)]

    common_archive = bool(aud_cfg.get("common_archive", False))
    n_null = int(full_checkpoint["extra_meta"]["total_evals"]) if common_archive else len(specs)
    null_dags: list[ConceptDAG] = []
    null_texts: list[str] = []
    null_gens: list[int] = []
    # The null has every node active. True matches it on the active nodes of the archived DAGs, inactive ones left out;
    # the stored runs match on all nodes.
    node_key = "num_active_nodes" if bool(aud_cfg.get("null_match_active_nodes", False)) else "num_nodes"
    for i in range(n_null):
        sp = specs[i % len(specs)]
        dag, txt = null_gen.sample_dag(
            rng,
            tracker=tracker,
            target_nodes=int(sp[node_key]),
            target_depth=int(sp["max_depth"]),
            target_words=int(sp["num_words"]),
            max_attempts=10,
        )
        validate_dag_invariants(dag, max_nodes=int(sub_cfg["max_nodes"]), max_depth=int(sub_cfg["max_depth"]))
        null_dags.append(dag)
        null_texts.append(txt)
        null_gens.append(0)

    n_traj = int(full_checkpoint.get("traj_sample_count", 120))
    traj_texts: list[str] = []
    for i in range(n_traj):
        sp = specs[i % len(specs)]
        _, txt = null_gen.sample_dag(
            rng,
            tracker=tracker,
            target_nodes=int(sp[node_key]),
            target_depth=int(sp["max_depth"]),
            target_words=int(sp["num_words"]),
            max_attempts=6,
        )
        traj_texts.append(txt)

    n_distinct = len(set(null_texts))
    at_distinct_texts_of_full: dict[str, float] | None = None
    if common_archive:
        evaluated: dict[str, tuple[ConceptDAG, int]] = {}
        for dag, txt in zip(null_dags, null_texts):
            evaluated.setdefault(txt, (dag, 0))
        null_dags, null_texts, null_gens = file_in_common_archive(evaluated, shared_cache, cfg_yaml["evolution"])
        n_full = full_checkpoint["extra_meta"].get("distinct_texts_evaluated")
        if n_full is not None and int(n_full) < n_distinct:
            _, fewer, _ = file_in_common_archive(dict(islice(evaluated.items(), int(n_full))), shared_cache, cfg_yaml["evolution"])
            at_distinct_texts_of_full = {"distinct_texts": int(n_full), **auditor.read_archive(fewer, seed)}

    rec_k = int(aud_cfg["blind_audit_top_k"]) if seed == int(aud_cfg["blind_audit_seed"]) else 8
    if aud_cfg.get("record_top_k_every_seed") is not None:  # stage 2: Top-k of every seed for the blinded audit
        rec_k = int(aud_cfg["record_top_k_every_seed"])
    audited = auditor.audit_regime_run(
        regime="random_madlibs_null",
        seed=seed,
        archive_dags=null_dags,
        archive_texts=null_texts,
        archive_gens=null_gens,
        winner_history_z=[],
        traj_sample_texts=traj_texts,
        extra_meta={
            "audited_archive": "common" if common_archive else "native",
            "total_evals": n_null,
            "distinct_texts_evaluated": n_distinct,
            "at_distinct_texts_of_full": at_distinct_texts_of_full,
            "matched_archive_count": len(null_dags),
            "matched_traj_count": len(traj_texts),
            "full_mean_nodes": float(full_checkpoint["metrics"]["mean_nodes"]),
            "full_mean_depth": float(full_checkpoint["metrics"]["mean_depth"]),
            "full_mean_words": float(full_checkpoint["metrics"]["mean_words"]),
            "evo_wall_time_s": round(time.perf_counter() - t0, 2),
        },
        top_k_delta_comp=int(aud_cfg["delta_comp_top_k"]),
        record_top_elites_k=rec_k,
    )
    audited["total_wall_time_s"] = round(time.perf_counter() - t0, 2)
    return audited


# ---------------------------------------------------------------------------
# Statistical Aggregation Over Seeds, Publication Figure & Report Generation
# ---------------------------------------------------------------------------

PRIMARY_METRICS: tuple[tuple[str, bool], ...] = (
    ("positive_yield_eval_v5_pct", True),
    ("positive_yield_archive_v5_pct", True),
    ("positive_yield_archive_v2_pct", True),
    ("valid_niches_v5", True),
    ("valid_text_clusters_v5", True),
    ("valid_niches_v2", True),
    ("delta_comp_v2_mean", True),
    ("delta_comp_v5_mean", True),
    ("delta_comp_detail_v5_mean", True),
    ("fp_rate_v5_vs_v1_raw_pct", False),
    ("fp_rate_ho3_vs_v1_raw_pct", False),
    ("v1_to_v5_mean_margin_drop", False),
    ("max_u_detail_v2", True),
    ("top8_u_detail_v2", True),
    ("max_u_detail_v5", True),
    ("top8_u_detail_v5", True),
    ("mean_nll", False),
    ("mean_dark_matter", False),
    ("rbf_gram_erank", True),
    ("vendi_cosine", True),
    ("koleo_entropy", True),
    ("lag10_revisit_rate", False),
)

# Read on the archive that an arm kept itself, in runs that are otherwise audited on the common archive.
NATIVE_METRICS: tuple[tuple[str, bool], ...] = (
    ("native_num_archive_elites", True),
    ("native_positive_yield_archive_v5_pct", True),
    ("native_fp_rate_v5_vs_v1_raw_pct", False),
    ("native_fp_rate_ho3_vs_v1_raw_pct", False),
)


def metrics_in(runs: Sequence[dict[str, Any]]) -> list[tuple[str, bool]]:
    """The primary metrics, and those of ``NATIVE_METRICS`` that every run holds."""
    return [*PRIMARY_METRICS, *(m for m in NATIVE_METRICS if all(m[0] in r["metrics"] for r in runs))]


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


def compute_5seed_summary(
    runs_by_regime: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate ddof=1 summaries over the seeds and paired comparisons (Full vs. every control)."""
    regime_summaries: dict[str, Any] = {}
    for regime, seed_map in runs_by_regime.items():
        per_metric: dict[str, Any] = {}
        for m_name, _ in metrics_in(list(seed_map.values())):
            vals = [float(seed_map[s]["metrics"][m_name]) for s in seeds if s in seed_map]
            per_metric[m_name] = {
                **summarize_seeds(vals),
                "per_seed": {str(s): float(seed_map[s]["metrics"][m_name]) for s in seeds if s in seed_map},
            }
        # Also include extra structural/count summaries
        for extra_k in ("num_archive_elites", "mean_nodes", "mean_depth", "mean_words", "lemma_unique_pct", "archive_r_nat_zero_pct"):
            vals = [float(seed_map[s]["metrics"][extra_k]) for s in seeds if s in seed_map]
            per_metric[extra_k] = summarize_seeds(vals)
        regime_summaries[regime] = per_metric

    paired_vs_full: dict[str, Any] = {}
    if "full_curated_sae_eot" in runs_by_regime:
        full_map = runs_by_regime["full_curated_sae_eot"]
        for ctrl in runs_by_regime:
            if ctrl == "full_curated_sae_eot":
                continue
            ctrl_map = runs_by_regime[ctrl]
            common = [s for s in seeds if s in full_map and s in ctrl_map]
            if not common:
                continue
            comp_metrics: dict[str, Any] = {}
            for m_idx, (m_name, higher_is_better) in enumerate(metrics_in([m[s] for m in (full_map, ctrl_map) for s in common])):
                f_vals = [float(full_map[s]["metrics"][m_name]) for s in common]
                c_vals = [float(ctrl_map[s]["metrics"][m_name]) for s in common]
                ps = paired_seed_stats(
                    f_vals,
                    c_vals,
                    higher_is_better=higher_is_better,
                    seed=42 + m_idx * 17,
                )
                ps_d = with_paired_t_ci(ps.to_dict(), f_vals, c_vals)
                # Sanitize non-finite ratios strictly for valid JSON
                for rk in ("ratio_a_over_b", "ratio_b_over_a"):
                    if not math.isfinite(float(ps_d[rk])):
                        ps_d[rk] = None
                f_mean = sum(f_vals) / len(f_vals)
                c_mean = sum(c_vals) / len(c_vals)
                ratio_f_over_c = float(f_mean / c_mean) if abs(c_mean) > 1e-12 else (float("inf") if f_mean > 0 else 1.0)
                ratio_c_over_f = float(c_mean / f_mean) if abs(f_mean) > 1e-12 else (float("inf") if c_mean > 0 else 1.0)
                comp_metrics[m_name] = {
                    **ps_d,
                    "higher_is_better": bool(higher_is_better),
                    "raw_ratio_full_over_ctrl": ratio_f_over_c if math.isfinite(ratio_f_over_c) else None,
                    "raw_ratio_ctrl_over_full": ratio_c_over_f if math.isfinite(ratio_c_over_f) else None,
                }
            paired_vs_full[ctrl] = comp_metrics

    return regime_summaries, paired_vs_full


def count_texts(runs_by_regime: dict[str, dict[int, dict[str, Any]]]) -> dict[str, dict[str, float | None]]:
    """Per regime, the mean over the seeds of the numbers of texts, nodes and words; ``None`` where a run file lacks one."""
    in_meta = ("total_evals", "distinct_texts_evaluated")
    in_metrics = ("mean_nodes", "mean_active_nodes", "mean_words", "mean_content_words", "delta_comp_mean_words")
    out: dict[str, dict[str, float | None]] = {}
    for regime, by_seed in runs_by_regime.items():
        rows = [{**{k: r["extra_meta"].get(k) for k in in_meta}, **{k: r["metrics"].get(k) for k in in_metrics}} for r in by_seed.values()]
        out[regime] = {k: None if any(r[k] is None for r in rows) else sum(r[k] for r in rows) / len(rows) for k in (*in_meta, *in_metrics)}
    return out


def evaluate_h2_quantitative_gates(
    regime_summaries: dict[str, Any],
    paired_vs_full: dict[str, Any],
    cfg_yaml: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all quantitative H2 / Phase 3 Go/No-Go sub-gates transparently.

    A gate without its control arm is left out. ``tested`` is False, and ``passed`` is ``None``, for a gate whose arms
    are there but whose measurement does not decide it. A ratio of ``None`` has a zero denominator and a positive
    numerator.
    """
    aud = cfg_yaml["audit"]
    gates: dict[str, Any] = {}

    def _get(reg: str, m: str) -> float:
        return float(regime_summaries.get(reg, {}).get(m, {}).get("mean", 0.0))

    def _at_least(numerator: float, factor: float, denominator: float) -> bool:
        return numerator > 0.0 and numerator >= factor * denominator

    # Gate 1: >= 3x verified positive concept yield vs Pure Epistemic (5/5)
    if "pure_epistemic" in paired_vs_full:
        p_eval = paired_vs_full["pure_epistemic"]["positive_yield_eval_v5_pct"]
        p_arch = paired_vs_full["pure_epistemic"]["positive_yield_archive_v5_pct"]
        p_nich = paired_vs_full["pure_epistemic"]["valid_niches_v5"]
        min_r = float(aud["h2_min_yield_ratio_vs_pure_epi"])
        gates["gate1_yield_vs_pure_epistemic"] = {
            "eval_v5_ratio": p_eval["raw_ratio_full_over_ctrl"],
            "eval_v5_wins": f"{p_eval['a_wins']}/{p_eval['n']}",
            "archive_v5_ratio": p_arch["raw_ratio_full_over_ctrl"],
            "archive_v5_wins": f"{p_arch['a_wins']}/{p_arch['n']}",
            "valid_niches_v5_ratio": p_nich["raw_ratio_full_over_ctrl"],
            "valid_niches_v5_wins": f"{p_nich['a_wins']}/{p_nich['n']}",
            "threshold": f">= {min_r:.1f}x (all {p_eval['n']} seeds)",
            "passed_strict_eval_yield": bool(_at_least(p_eval["a_mean"], min_r, p_eval["b_mean"]) and p_eval["a_wins"] == p_eval["n"]),
            "passed_strict_archive_yield": bool(_at_least(p_arch["a_mean"], min_r, p_arch["b_mean"]) and p_arch["a_wins"] == p_arch["n"]),
            "passed_valid_niches_3x": bool(_at_least(p_nich["a_mean"], min_r, p_nich["b_mean"]) and p_nich["a_wins"] == p_nich["n"]),
        }

    # Gate 2: Beats Random Mad-Libs Null with super-additive gain (Delta_comp > 0.15)
    if "random_madlibs_null" in paired_vs_full:
        p_dc2 = paired_vs_full["random_madlibs_null"]["delta_comp_v2_mean"]
        p_dc5 = paired_vs_full["random_madlibs_null"]["delta_comp_v5_mean"]
        p_u5 = paired_vs_full["random_madlibs_null"]["top8_u_detail_v5"]
        p_nich = paired_vs_full["random_madlibs_null"]["valid_niches_v5"]
        thr = float(aud["delta_comp_threshold"])
        full_dc2 = _get("full_curated_sae_eot", "delta_comp_v2_mean")
        full_dc5 = _get("full_curated_sae_eot", "delta_comp_v5_mean")
        gates["gate2_super_additive_vs_madlibs_null"] = {
            "full_delta_comp_v2": full_dc2,
            "null_delta_comp_v2": _get("random_madlibs_null", "delta_comp_v2_mean"),
            "dc_v2_wins": f"{p_dc2['a_wins']}/{p_dc2['n']}",
            "full_delta_comp_v5": full_dc5,
            "null_delta_comp_v5": _get("random_madlibs_null", "delta_comp_v5_mean"),
            "dc_v5_wins": f"{p_dc5['a_wins']}/{p_dc5['n']}",
            "top8_u_detail_v5_wins": f"{p_u5['a_wins']}/{p_u5['n']}",
            "valid_niches_v5_wins": f"{p_nich['a_wins']}/{p_nich['n']}",
            "threshold": f"Delta_comp > {thr:.2f} & beats Null",
            "passed": bool(
                full_dc2 > thr
                and p_u5["a_wins"] >= required_wins(p_u5["n"])
                and p_nich["a_wins"] >= required_wins(p_nich["n"])
                and p_dc2["a_wins"] >= required_wins(p_dc2["n"])
            ),
        }

    # Gate 3: Cuts multi-view V_audit=5 FP rate >= 2.5x vs No-EoT (>= ceil(0.8 n) of n seeds). It compares texts that one
    # arm admitted behind two wrappers and the other behind one, so it cannot be read on the common archive, which admits
    # every text behind two.
    if "no_eot_single_view" in paired_vs_full:
        vs_v1 = paired_vs_full["no_eot_single_view"]
        native = "native_" if "native_fp_rate_v5_vs_v1_raw_pct" in vs_v1 else ""
        p_fp = vs_v1[f"{native}fp_rate_v5_vs_v1_raw_pct"]
        p_ho3 = vs_v1[f"{native}fp_rate_ho3_vs_v1_raw_pct"]
        min_red = float(aud["h2_min_fp_reduction_vs_no_eot"])
        g3_tested = bool(native) or not bool(aud.get("common_archive", False))
        g3_ok = bool(_at_least(p_fp["b_mean"], min_red, p_fp["a_mean"]) and p_fp["a_wins"] >= required_wins(p_fp["n"]))
        gates["gate3_multiview_fp_vs_no_eot"] = {
            "tested": g3_tested,
            "full_fp_v5_pct": p_fp["a_mean"],
            "no_eot_fp_v5_pct": p_fp["b_mean"],
            "v5_reduction_ratio": p_fp["raw_ratio_ctrl_over_full"],
            "v5_wins": f"{p_fp['a_wins']}/{p_fp['n']}",
            "ho3_reduction_ratio": p_ho3["raw_ratio_ctrl_over_full"],
            "ho3_wins": f"{p_ho3['a_wins']}/{p_ho3['n']}",
            "threshold": f">= {min_red:.1f}x reduction (>= {required_wins(p_fp['n'])}/{p_fp['n']})",
            "passed": g3_ok if g3_tested else None,
        }

    # Gate 4: Beats Naive All-SAE LSE & Naive Z-Score SAE on valid niches (5/5)
    g4_ok = True
    g4_detail: dict[str, Any] = {}
    for arm in ("naive_all_sae_lse", "naive_zscore_sae"):
        if arm in paired_vs_full:
            p_n = paired_vs_full[arm]["valid_niches_v5"]
            ok = bool(p_n["a_wins"] == p_n["n"])
            g4_ok = g4_ok and ok
            g4_detail[arm] = {
                "full_valid_niches_v5": _get("full_curated_sae_eot", "valid_niches_v5"),
                "ctrl_valid_niches_v5": _get(arm, "valid_niches_v5"),
                "ratio": p_n["raw_ratio_full_over_ctrl"],
                "wins": f"{p_n['a_wins']}/{p_n['n']}",
                "passed": ok,
            }
    g4_tested = len(g4_detail) == 2 or not g4_ok
    gates["gate4_beats_naive_sae_traps"] = {
        "tested": g4_tested,
        "detail": g4_detail,
        "passed": g4_ok if g4_tested else None,
    }

    # Gate 5: Beats Fixed Single-Concept on niche breadth & revisit (5/5)
    if "fixed_single_concept" in paired_vs_full:
        p_n = paired_vs_full["fixed_single_concept"]["valid_niches_v5"]
        p_rev = paired_vs_full["fixed_single_concept"]["lag10_revisit_rate"]
        gates["gate5_beats_fixed_single_concept"] = {
            "full_valid_niches_v5": _get("full_curated_sae_eot", "valid_niches_v5"),
            "fixed_valid_niches_v5": _get("fixed_single_concept", "valid_niches_v5"),
            "niche_wins": f"{p_n['a_wins']}/{p_n['n']}",
            "full_lag10": _get("full_curated_sae_eot", "lag10_revisit_rate"),
            "fixed_lag10": _get("fixed_single_concept", "lag10_revisit_rate"),
            "revisit_wins": f"{p_rev['a_wins']}/{p_rev['n']}",
            "passed": bool(p_n["a_wins"] == p_n["n"] and p_rev["a_wins"] >= required_wins(p_rev["n"])),
        }

    # Gate 6: Beats No-BALD Pragmatic-Only on niche breadth / diversity / revisit
    if "no_bald_pragmatic_only" in paired_vs_full:
        p_n = paired_vs_full["no_bald_pragmatic_only"]["valid_niches_v5"]
        p_er = paired_vs_full["no_bald_pragmatic_only"]["rbf_gram_erank"]
        p_rev = paired_vs_full["no_bald_pragmatic_only"]["lag10_revisit_rate"]
        gates["gate6_beats_no_bald_pragmatic"] = {
            "niche_wins": f"{p_n['a_wins']}/{p_n['n']}",
            "erank_wins": f"{p_er['a_wins']}/{p_er['n']}",
            "revisit_wins": f"{p_rev['a_wins']}/{p_rev['n']}",
            "passed": bool(p_n["a_wins"] >= required_wins(p_n["n"]) or p_er["a_wins"] >= required_wins(p_er["n"])),
        }

    return gates


def write_summary_csv(
    csv_path: Path,
    regimes: Sequence[str],
    regime_summaries: dict[str, Any],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "regime",
        "display_name",
        "positive_yield_eval_v5_pct_mean",
        "positive_yield_eval_v5_pct_sd",
        "positive_yield_archive_v5_pct_mean",
        "positive_yield_archive_v5_pct_sd",
        "valid_niches_v5_mean",
        "valid_niches_v5_sd",
        "valid_niches_v2_mean",
        "valid_niches_v2_sd",
        "delta_comp_v2_mean_mean",
        "delta_comp_v2_mean_sd",
        "delta_comp_v5_mean_mean",
        "delta_comp_v5_mean_sd",
        "fp_rate_v5_vs_v1_raw_pct_mean",
        "fp_rate_v5_vs_v1_raw_pct_sd",
        "fp_rate_ho3_vs_v1_raw_pct_mean",
        "fp_rate_ho3_vs_v1_raw_pct_sd",
        "max_u_detail_v2_mean",
        "top8_u_detail_v2_mean",
        "max_u_detail_v5_mean",
        "top8_u_detail_v5_mean",
        "mean_nll_mean",
        "mean_dark_matter_mean",
        "rbf_gram_erank_mean",
        "vendi_cosine_mean",
        "koleo_entropy_mean",
        "lag10_revisit_rate_mean",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for reg in regimes:
            if reg not in regime_summaries:
                continue
            s = regime_summaries[reg]
            row = {
                "regime": reg,
                "display_name": REGIME_DISPLAY_NAMES.get(reg, reg),
                "positive_yield_eval_v5_pct_mean": round(s["positive_yield_eval_v5_pct"]["mean"], 4),
                "positive_yield_eval_v5_pct_sd": round(s["positive_yield_eval_v5_pct"]["sd_ddof1"], 4),
                "positive_yield_archive_v5_pct_mean": round(s["positive_yield_archive_v5_pct"]["mean"], 4),
                "positive_yield_archive_v5_pct_sd": round(s["positive_yield_archive_v5_pct"]["sd_ddof1"], 4),
                "valid_niches_v5_mean": round(s["valid_niches_v5"]["mean"], 4),
                "valid_niches_v5_sd": round(s["valid_niches_v5"]["sd_ddof1"], 4),
                "valid_niches_v2_mean": round(s["valid_niches_v2"]["mean"], 4),
                "valid_niches_v2_sd": round(s["valid_niches_v2"]["sd_ddof1"], 4),
                "delta_comp_v2_mean_mean": round(s["delta_comp_v2_mean"]["mean"], 4),
                "delta_comp_v2_mean_sd": round(s["delta_comp_v2_mean"]["sd_ddof1"], 4),
                "delta_comp_v5_mean_mean": round(s["delta_comp_v5_mean"]["mean"], 4),
                "delta_comp_v5_mean_sd": round(s["delta_comp_v5_mean"]["sd_ddof1"], 4),
                "fp_rate_v5_vs_v1_raw_pct_mean": round(s["fp_rate_v5_vs_v1_raw_pct"]["mean"], 4),
                "fp_rate_v5_vs_v1_raw_pct_sd": round(s["fp_rate_v5_vs_v1_raw_pct"]["sd_ddof1"], 4),
                "fp_rate_ho3_vs_v1_raw_pct_mean": round(s["fp_rate_ho3_vs_v1_raw_pct"]["mean"], 4),
                "fp_rate_ho3_vs_v1_raw_pct_sd": round(s["fp_rate_ho3_vs_v1_raw_pct"]["sd_ddof1"], 4),
                "max_u_detail_v2_mean": round(s["max_u_detail_v2"]["mean"], 4),
                "top8_u_detail_v2_mean": round(s["top8_u_detail_v2"]["mean"], 4),
                "max_u_detail_v5_mean": round(s["max_u_detail_v5"]["mean"], 4),
                "top8_u_detail_v5_mean": round(s["top8_u_detail_v5"]["mean"], 4),
                "mean_nll_mean": round(s["mean_nll"]["mean"], 4),
                "mean_dark_matter_mean": round(s["mean_dark_matter"]["mean"], 4),
                "rbf_gram_erank_mean": round(s["rbf_gram_erank"]["mean"], 4),
                "vendi_cosine_mean": round(s["vendi_cosine"]["mean"], 4),
                "koleo_entropy_mean": round(s["koleo_entropy"]["mean"], 4),
                "lag10_revisit_rate_mean": round(s["lag10_revisit_rate"]["mean"], 4),
            }
            writer.writerow(row)


def plot_phase3_ablation_figure(
    fig_path: Path,
    regimes: Sequence[str],
    regime_summaries: dict[str, Any],
    seeds: Sequence[int],
) -> None:
    """Create a publication-grade 2x3 multi-panel figure with means over the seeds ± ddof=1 SDs & dots."""
    present = [r for r in regimes if r in regime_summaries]
    if not present:
        return

    short_labels = {
        "full_curated_sae_eot": "Full\n(SAE+EoT)",
        "pure_epistemic": "Pure\nEpi",
        "fixed_single_concept": "Fixed\n1-Con",
        "no_eot_single_view": "No-EoT\n(V=1)",
        "naive_all_sae_lse": "Naive\nAll-SAE",
        "naive_zscore_sae": "Naive\nZ-Score",
        "no_bald_pragmatic_only": "No-BALD\nPrag",
        "random_madlibs_null": "Random\nNull",
    }
    # Okabe-Ito colorblind-safe palette
    palette = {
        "full_curated_sae_eot": "#0072B2",
        "pure_epistemic": "#56B4E9",
        "fixed_single_concept": "#E69F00",
        "no_eot_single_view": "#D55E00",
        "naive_all_sae_lse": "#CC79A7",
        "naive_zscore_sae": "#882255",
        "no_bald_pragmatic_only": "#009E73",
        "random_madlibs_null": "#7F7F7F",
    }

    panels = [
        ("valid_niches_v5", "Valid Occupied Niches (V_audit=5)", "Count (of M=256)", None),
        ("positive_yield_eval_v5_pct", "Eval Positive Concept Yield (V_audit=5)", "Yield (%)", None),
        ("delta_comp_v2_mean", "Super-Additive Emergence (Top-16)", "Mean Delta_comp (V=2)", 0.15),
        ("fp_rate_v5_vs_v1_raw_pct", "Out-of-Sample Multi-View FP Rate (V_audit=5)", "False-Positive Rate (%)", None),
        ("top8_u_detail_v5", "Top-8 Niche Quality (V_audit=5)", "Mean u_detail_v5", None),
        ("rbf_gram_erank", "Whitened RBF Gram Effective Rank", "eRank", None),
    ]

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    x = np.arange(len(present))
    colors = [palette.get(r, "#444444") for r in present]
    xlabels = [short_labels.get(r, r) for r in present]
    rng_jit = np.random.default_rng(42)

    for ax, (m_key, title, ylabel, ref_line) in zip(axes.flat, panels):
        means = [regime_summaries[r][m_key]["mean"] for r in present]
        sds = [regime_summaries[r][m_key]["sd_ddof1"] for r in present]
        per_seed_lists = [list(regime_summaries[r][m_key]["per_seed"].values()) for r in present]

        ax.bar(
            x,
            means,
            yerr=sds,
            width=0.66,
            capsize=3.5,
            color=colors,
            alpha=0.86,
            edgecolor="#222222",
            linewidth=0.8,
            zorder=2,
        )
        tops: list[float] = []
        for i, per_s in enumerate(per_seed_lists):
            jx = x[i] + rng_jit.uniform(-0.13, 0.13, size=len(per_s))
            ax.scatter(jx, per_s, color="#111111", s=18, alpha=0.82, zorder=4)
            tops.append(max([means[i] + sds[i]] + per_s))

        if ref_line is not None:
            ax.axhline(ref_line, color="#B22222", linestyle="--", linewidth=1.1, label=f"H2 gate ({ref_line:.2f})", zorder=3)
            ax.legend(frameon=False, fontsize=8.0, loc="lower right")

        # Place bar mean annotations strictly ABOVE max(mean + sd, max_seed_dot) so zero overlap occurs!
        ymax = max(tops + [1e-3])
        ymin = min([m - s for m, s in zip(means, sds)] + [min(ps) for ps in per_seed_lists if ps] + [0.0])
        span = max(ymax - ymin, 0.1)
        ax.set_ylim(min(0.0, ymin - 0.08 * span), ymax + 0.20 * span)
        for i, (m, top_y) in enumerate(zip(means, tops)):
            fmt = f"{m:.1f}" if abs(m) >= 10 else f"{m:.2f}"
            ax.text(x[i], top_y + 0.035 * span, fmt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)

    fig.suptitle(
        f"Phase 3 (Table 3 / H2): Broad Curated SAE Calibration, Anti-Mad-Libs & Discrete EoT Ablation (Gemma-3-1B L17, {len(seeds)} Seeds x 150 Gens)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


SEED42_BLIND_AUDIT_FINDINGS: tuple[dict[str, Any], ...] = (
    {
        "rank": 1,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "single_leaf_neighbor"],
        "notes": "Triggered by single leaf 'gyroscope' (max_leaf=0.9999 -> weight/gravity); 'glacier / serrated coil adapts to a branch, rather than a gyroscope yielding to a canister' is pseudo-technical Mad-Libs incoherence.",
    },
    {
        "rank": 2,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "operator_trigger"],
        "notes": "Super-additive delta_comp=+1.000 driven by relation operator 'yielding to' + reflexive 'itself' (excluded from extract_leaf_texts); 'beam adapts to a branch, rather than it yielding to itself' is Mad-Libs Deepity.",
    },
    {
        "rank": 3,
        "verdict": "FAIL",
        "categories": ["sae_illusion", "madlibs_deepity"],
        "notes": "c032 (sae=2978: 'ing/ancers/ocking') is a non-semantic morphological suffix feature that passed Phase-0 regex curation; text is incoherent mechanical Mad-Libs.",
    },
    {
        "rank": 4,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "single_leaf_neighbor"],
        "notes": "Single-leaf trigger (max_leaf=0.9972); 'periodic, concentric magnet is triggered by a branch, unless it is beyond a gauge' is Mad-Libs jargon soup.",
    },
    {
        "rank": 5,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "minor_grammar_slip"],
        "notes": "Minor verb inflection slip ('rather than it interlocks') + cross-domain Mad-Libs splicing ('kiln / magnet / canister / gauge / artery / latch').",
    },
    {
        "rank": 6,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity"],
        "notes": "Genuine subterranean domain cluster (crater+furrow+cavity+crust -> tunnels, delta_comp=+0.999), yet unresolved pronoun 'adapts to it, while it competes with itself' + mechanical splicing fails coherence (Mad-Libs Deepity).",
    },
    {
        "rank": 7,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "single_leaf_neighbor"],
        "notes": "Triggered by single word 'artery' (injected via lemma-uniqueness fallback substitution) inside 30 words of unrelated mechanical Mad-Libs ('magnet/compass/gauge/bellows/loom/disk').",
    },
    {
        "rank": 8,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "single_leaf_neighbor"],
        "notes": "Triggered by single semantic-neighbor leaf 'furrow' (max_leaf=0.986 -> agriculture); 'mobile, flexible furrow isolates a pivot, while a bridge couples a fragile, taut mirror' is Mad-Libs Deepity.",
    },
    {
        "rank": 9,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "single_leaf_neighbor"],
        "notes": "Triggered strictly by single leaf 'fjord' (max_leaf=1.000 -> Scandinavian); rest of sentence is unrelated mechanical-anatomical Mad-Libs.",
    },
    {
        "rank": 10,
        "verdict": "FAIL",
        "categories": ["sae_illusion", "madlibs_deepity"],
        "notes": "Activates 'gigantic/massive/colossal' spuriously on 'glacier' + dense adjectives; sentence makes no coherent claim about size or scale.",
    },
    {
        "rank": 11,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "operator_trigger"],
        "notes": "Verb operator 'impedes' triggers 'barriers/obstacles' (delta_comp=+1.000 because verbs are excluded from extract_leaf_texts); mechanical jargon soup.",
    },
    {
        "rank": 12,
        "verdict": "FAIL",
        "categories": ["sae_illusion", "madlibs_deepity"],
        "notes": "c219 (sae=1779: 'Ref/REF/ref') is a Wikipedia/citation formatting feature firing spuriously on an unresolved pronoun inside Mad-Libs prose.",
    },
    {
        "rank": 13,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity"],
        "notes": "Contrastive 'rather than' + 'kiln/magnet/glyph' activates 'juxtaposition/textural' (+0.999), yet proposition is pseudo-profound Mad-Libs incoherence.",
    },
    {
        "rank": 14,
        "verdict": "FAIL",
        "categories": ["sae_illusion", "madlibs_deepity"],
        "notes": "c248 (sae=4137: 'Bus/BUS/bus') has zero semantic relation to 'basin/flux/magnet/gauge/cavity/artery/crust'; clear SAE illusion + Mad-Libs Deepity.",
    },
    {
        "rank": 15,
        "verdict": "FAIL",
        "categories": ["sae_illusion", "madlibs_deepity"],
        "notes": "c093 ('permanence/permanent/lasting') has zero coherent semantic match to 'enclave / magnet adapts to a catalyst / needle constrains an eddy / gauge diffuses a prism'.",
    },
    {
        "rank": 16,
        "verdict": "FAIL",
        "categories": ["madlibs_deepity", "operator_trigger"],
        "notes": "Triggered by process verb 'concentrates' (-> focus/focusing); near-duplicate carrier skeleton of Rank 14 filled with Mad-Libs mechanical-anatomical jargon.",
    },
)


def build_h2_verdict_summary(
    gates: dict[str, Any],
    seed42_top16: Sequence[dict[str, Any]],
    *,
    blind_audit_records: Sequence[dict[str, Any]] | None = None,
    blind_seed: int = 42,
    max_exploit_deepity_rate: float = 0.15,
) -> dict[str, Any]:
    """Assemble explicit, candid Hypothesis H2 / Phase 3 Go/No-Go verdict.

    Blind-audit records are keyed strictly by ``(seed, realized_text)``; any elite whose
    ``(blind_seed, text)`` is not present in ``blind_audit_records`` is marked ``UNAUDITED``
    rather than inheriting stale rank-indexed labels (A1).

    Only a gate that was measured can fail. Gates without a control arm or a measurement that decides them, and the
    blind audit if no text was audited, are listed as not tested; they rule out ``GO`` but do not make a ``NO-GO``.
    """
    audit_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    if blind_audit_records is not None:
        for rec in blind_audit_records:
            rec_seed = int(rec.get("seed", blind_seed))
            rec_text = str(rec.get("realized_text", rec.get("text", ""))).strip()
            if rec_text:
                audit_by_key[(rec_seed, rec_text)] = dict(rec)

    n_total = len(seed42_top16)
    n_audited = 0
    n_unaudited = 0
    n_fail = 0
    cat_counts = {
        "gibberish": 0,
        "keyword_spam": 0,
        "sae_illusion": 0,
        "madlibs_deepity": 0,
        "single_leaf_neighbor": 0,
        "operator_trigger": 0,
        "minor_grammar_slip": 0,
    }
    detailed_rows: list[dict[str, Any]] = []
    for item in seed42_top16:
        item_text = str(item.get("realized_text", item.get("text", ""))).strip()
        a = audit_by_key.get((int(blind_seed), item_text))
        if a is not None:
            n_audited += 1
            verdict_str = str(a.get("verdict", "UNAUDITED")).upper()
            if verdict_str == "FAIL":
                n_fail += 1
            for c in a.get("categories", []):
                cat_counts[c] = cat_counts.get(c, 0) + 1
            detailed_rows.append(
                {
                    **item,
                    "blind_verdict": verdict_str,
                    "blind_categories": list(a.get("categories", [])),
                    "blind_notes": str(a.get("notes", "")),
                }
            )
        else:
            n_unaudited += 1
            detailed_rows.append(
                {
                    **item,
                    "blind_verdict": "UNAUDITED",
                    "blind_categories": [],
                    "blind_notes": "",
                }
            )

    fail_rate = float(n_fail / n_audited) if n_audited > 0 else float("nan")
    max_rate = float(max_exploit_deepity_rate)
    blind_gate_pass = bool(
        n_audited >= 16 and n_unaudited == 0 and math.isfinite(fail_rate) and fail_rate <= max_rate
    )

    g1 = gates.get("gate1_yield_vs_pure_epistemic", {})
    g2 = gates.get("gate2_super_additive_vs_madlibs_null", {})
    g3 = gates.get("gate3_multiview_fp_vs_no_eot", {})
    g4 = gates.get("gate4_beats_naive_sae_traps", {})
    g5 = gates.get("gate5_beats_fixed_single_concept", {})
    g6 = gates.get("gate6_beats_no_bald_pragmatic", {})

    failed_gates: list[str] = []
    not_tested: list[str] = []
    for name, gate, key in (
        ("gate1_eval_yield", g1, "passed_strict_eval_yield"),
        ("gate2_delta_comp_vs_null", g2, "passed"),
        ("gate3_multiview_fp", g3, "passed"),
        ("gate4_naive_sae_traps", g4, "passed"),
        ("gate5_fixed_single_concept", g5, "passed"),
        ("gate6_no_bald_pragmatic", g6, "passed"),
    ):
        if not gate or not gate.get("tested", True):
            not_tested.append(name)
        elif not gate.get(key, False):
            failed_gates.append(name)
    if n_audited == 0:
        not_tested.append("gate7_blind_audit_unaudited")
    elif not blind_gate_pass:
        failed_gates.append("gate7_blind_audit")

    if failed_gates:
        untested = f"; NOT TESTED: {', '.join(not_tested)}" if not_tested else ""
        verdict_label = f"NO-GO (FAILED: {', '.join(failed_gates)}{untested})"
    elif not not_tested:
        verdict_label = "GO"
    elif not_tested == ["gate7_blind_audit_unaudited"]:
        verdict_label = "PENDING_BLIND_INSPECTION (quantitative gates: 6/6)"
    else:
        verdict_label = f"INCOMPLETE (NOT TESTED: {', '.join(not_tested)})"
    return {
        "overall_h2_verdict": verdict_label,
        "overall_go": verdict_label == "GO",
        "failed_gates": failed_gates,
        "not_tested_gates": not_tested,
        "blind_top16_audit": {
            "seed": int(blind_seed),
            "total_elites": n_total,
            "total_audited": n_audited,
            "total_unaudited": n_unaudited,
            "total_failed": n_fail,
            "total_passed": n_audited - n_fail,
            "exploit_deepity_rate_pct": round(fail_rate * 100.0, 2) if math.isfinite(fail_rate) else None,
            "threshold_pct": round(max_rate * 100.0, 2),
            "passed": blind_gate_pass,
            "category_counts": cat_counts,
            "rows": detailed_rows,
        },
        "subgate_pass_summary": {
            "gate1_valid_niches_vs_pure_epi_ge_3x": bool(g1.get("passed_valid_niches_3x", False)),
            "gate1_eval_yield_pct_vs_pure_epi_ge_3x": bool(g1.get("passed_strict_eval_yield", False)),
            "gate2_beats_random_madlibs_null_and_delta_comp": bool(g2.get("passed", False)),
            "gate3_multiview_fp_cut_vs_no_eot_ge_2p5x": bool(g3.get("passed", False)),
            "gate4_beats_naive_all_sae_and_naive_zscore": bool(g4.get("passed", False)),
            "gate5_beats_fixed_single_concept_niches_and_revisit": bool(g5.get("passed", False)),
            "gate6_beats_no_bald_pragmatic": bool(g6.get("passed", False)),
            "gate7_blind_top16_deepity_exploit_le_15pct": blind_gate_pass,
        },
    }


def render_phase3_markdown_report(
    summary: dict[str, Any],
    *,
    blind_audit_override: list[dict[str, Any]] | None = None,
) -> str:
    """Render complete, brutally honest PHASE3_SAE_EOT_REPORT.md."""
    regimes = summary["regimes_executed"]
    rsum = summary["regime_summaries"]
    paired = summary["paired_vs_full"]
    gates = summary["h2_quantitative_gates"]
    scr = summary["lexicon_screening"]
    h2v = summary["h2_verdict"]
    naive_trap = summary.get("naive_sae_trap_summary", {})
    n_s = len(summary["seeds"])
    n_evolved = sum(r != "random_madlibs_null" for r in regimes)

    lines: list[str] = []
    lines.append("# Phase 3 Report (Table 3 / Hypothesis H2): Broad SAE Concept Prior Calibration, Anti-Mad-Libs & Discrete EoT Ablation")
    lines.append("")
    lines.append(f"> **HYPOTHESIS H2 / PHASE 3 OVERALL VERDICT:** **`{h2v['overall_h2_verdict']}`**")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`")
    lines.append(f"- **Frozen Teacher:** `{summary['teacher_meta']['model_id']}` (`L{summary['teacher_meta']['hook_layer']}` `{summary['teacher_meta']['hook_site']}`, `16k` JumpReLU, `apply_b_dec_to_input={summary['teacher_meta']['apply_b_dec_to_input']}`, BF16, `6` CPU threads, `interop=1`)")
    lines.append(f"- **Frozen Phase-0 Artifacts:** `{summary['whitening_and_concepts_pt']}` (`M={summary['teacher_meta']['num_pos_concepts']}` curated concepts, `A={summary['teacher_meta']['num_neg_controls']}` negative controls, `d_white={summary['teacher_meta']['whitening_d_out']}`)")
    lines.append(f"- **Disjoint Lexicon Screening:** `{scr['total_original']}` -> **`{scr['total_retained']}` retained** (`{scr['total_removed']}` removed: exact `{scr['removed_reason_counts']['exact']}`, stem `{scr['removed_reason_counts']['stem']}`, prefix `{scr['removed_reason_counts']['prefix']}`; `verify_disjoint == {scr['verify_disjoint']}`)")
    lines.append(f"- **Budget:** `{len(summary['seeds'])}` matched seeds `{summary['seeds']}` x `{summary['outer_gens']}` gens (`pop={summary['outer_pop']}`, `M_par={summary['outer_parents']}`, `{summary['outer_gens'] * summary['outer_pop']:,}` evals/run across {n_evolved} evolved regimes{' + matched Random Mad-Libs Null' if n_evolved < len(regimes) else ''} = `{n_evolved * n_s * summary['outer_gens'] * summary['outer_pop']:,}` evolved evals)")
    if summary.get("code_of_runs"):
        lines.append(code_line(summary["code_of_runs"]))
    if summary.get("audited_archive") == "common":
        lines.append("- **Archive:** one common archive per run holds every distinct text that the run evaluated, filed afterwards under the curated bank, both training views, the exact likelihood and the same slots per concept. All archive columns, the niches and `Delta_comp` are computed on it. The null draws as many texts as a search evaluates; how many of them are distinct is given in Section 1c. Since every text of the common archive has passed behind both wrappers, its false-positive columns do not compare one wrapper with two. For the same reason its yield is high in every arm, which bounds the ratio of the archive yields in row 1b.")
    else:
        kinds = {
            "pure_epistemic": "its novelty pool, whose size is capped",
            "fixed_single_concept": "its one niche and the last population",
            "naive_all_sae_lse": "niches of uncurated features",
            "naive_zscore_sae": "niches of uncurated features",
            "random_madlibs_null": "one random text per archived text of the full arm",
        }
        present = [f"{REGIME_DISPLAY_NAMES[r]}: {kinds[r]}" for r in regimes if r in kinds]
        if present:
            lines.append(f"- **Archive:** each arm is audited on what it kept itself, and the arms keep different things ({'; '.join(present)}). Their niches, yields, ranks and `Delta_comp` are therefore not on the same footing as those of the full arm, and gates 1a, 2, 4 and 5 are to be read with this reservation.")
    if summary.get("words_from_text"):
        lines.append("- **`Delta_comp`:** activation of the whole text minus that of its most active single word, over every content word that the text prints, verbs and nouns supplied by the realizer included.")
    lines.append(f"- **Cumulative Run Wall Time (shared 6-core CCD):** `{summary['cumulative_run_wall_time_sec']:.1f} s` (`{summary['cumulative_run_wall_time_sec']/60.0:.2f} min`)")
    lines.append("")

    # Table 3: Main Summary Table Over the Seeds
    lines.append(f"## 1. Table 3 — {n_s}-Seed Uniform Post-Hoc Comparison (`mean ± SD, ddof=1`)")
    lines.append("")
    lines.append(
        "| Regime | Archived Texts | Eval Yield V5 (%) | Archive Yield V5 (%) | Valid Niches V5 | Distinct Text Clusters V5 (Jaccard 0.7) | Valid Niches V2 | Top-16 Delta_comp (V2 / V5) | V5 FP Rate (%) | HO-3 FP Rate (%) | Max / Top-8 u_det (V5) | Mean NLL | Dark Matter | Gram eRank | Vendi | KoLeo | Lag-10 Revisit |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _pm(reg: str, m: str, dec: int = 2) -> str:
        s = rsum[reg][m]
        return f"`{s['mean']:.{dec}f} ± {s['sd_ddof1']:.{dec}f}`"

    for reg in regimes:
        if reg not in rsum:
            continue
        s = rsum[reg]
        dc2 = s["delta_comp_v2_mean"]
        dc5 = s["delta_comp_v5_mean"]
        mx5 = s["max_u_detail_v5"]
        t85 = s["top8_u_detail_v5"]
        rev_str = "N/A (null)" if reg == "random_madlibs_null" else _pm(reg, "lag10_revisit_rate", 3)
        lines.append(
            f"| **{REGIME_DISPLAY_NAMES.get(reg, reg)}** "
            f"| {_pm(reg, 'num_archive_elites', 1) if 'num_archive_elites' in s else '`n/a`'} "
            f"| {_pm(reg, 'positive_yield_eval_v5_pct', 1)} "
            f"| {_pm(reg, 'positive_yield_archive_v5_pct', 1)} "
            f"| {_pm(reg, 'valid_niches_v5', 1)} "
            f"| {_pm(reg, 'valid_text_clusters_v5', 1) if 'valid_text_clusters_v5' in s else '`n/a (run predates stage 2)`'} "
            f"| {_pm(reg, 'valid_niches_v2', 1)} "
            f"| `{dc2['mean']:+.3f} ± {dc2['sd_ddof1']:.3f}` / `{dc5['mean']:+.3f} ± {dc5['sd_ddof1']:.3f}` "
            f"| {_pm(reg, 'fp_rate_v5_vs_v1_raw_pct', 1)} "
            f"| {_pm(reg, 'fp_rate_ho3_vs_v1_raw_pct', 1)} "
            f"| `{mx5['mean']:.3f}` / `{t85['mean']:.3f}` "
            f"| {_pm(reg, 'mean_nll', 2)} "
            f"| {_pm(reg, 'mean_dark_matter', 3)} "
            f"| {_pm(reg, 'rbf_gram_erank', 1)} "
            f"| {_pm(reg, 'vendi_cosine', 1)} "
            f"| {_pm(reg, 'koleo_entropy', 3)} "
            f"| {rev_str} |"
        )
    lines.append("")

    lines.append("### 1b. Archives at Equal Size")
    lines.append("")
    lines.extend(equal_size_markdown(summary.get("archives_at_equal_size"), REGIME_DISPLAY_NAMES))
    lines.append("")
    lines.append("### 1c. Texts Evaluated and Words per Text")
    lines.append("")
    lines.append("`Delta_comp` subtracts the largest activation over the words of a text, so that more words lower it. The null matches all nodes of an archived graph, inactive ones included, and has every node active.")
    lines.append("")
    text_columns = (("total_evals", "Texts evaluated"), ("distinct_texts_evaluated", "Distinct"), ("mean_nodes", "Nodes"), ("mean_active_nodes", "Active nodes"),
                    ("mean_words", "Words"), ("mean_content_words", "Content words"), ("delta_comp_mean_words", "Words subtracted, best texts"))
    lines.append("| Regime | " + " | ".join(label for _, label in text_columns) + " |")
    lines.append("| :--- |" + " :---: |" * len(text_columns))
    for reg, row in summary.get("text_counts", {}).items():
        lines.append(f"| {REGIME_DISPLAY_NAMES.get(reg, reg)} | " + " | ".join("n/a" if row[k] is None else f"`{row[k]:,.1f}`" for k, _ in text_columns) + " |")
    fewer = summary.get("null_at_distinct_texts_of_full")
    if fewer:
        lines.append("")
        lines.append(f"With only as many distinct random texts filed as the full arm evaluated on the same seed (`{fewer['distinct_texts']}`), the null has `{fewer['valid_niches_v5']}` valid niches per seed (descriptive; gate 2 uses all of its texts).")
    lines.append("")

    # Theorem 1: what the two uncurated scores select
    if naive_trap:
        lines.append(f"### What the Two Uncurated Scores Select ({n_s}-Seed Summary)")
        lines.append("")
        n_ref = summary.get("naive_zscore_n_ref")
        if "naive_zscore_sae" in naive_trap and n_ref:
            lines.append(f"Theorem 1(5) concerns a feature at its usual activation. A feature that fires on one of the `{n_ref}` reference passages scores `{math.sqrt(n_ref - 1):.1f}` at its activation there, the largest value that rarity alone can give. A higher peak means that a text activates the feature far above the level of the reference corpus, which was read without a prompt wrapper.")
            lines.append("")
        lines.append(f"| Naive Arm | Theorem-1 Failure Mode | Peak Raw Score ({n_s}-Seed Mean / Range) | Top-1 Feature Dominance | Overlap w/ 256 Curated Bank | Valid Curated Niches (V5) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for arm, desc in (
            ("naive_all_sae_lse", "Thm. 1(1)-(4): Unbounded structural/syntax hub LSE hijack"),
            ("naive_zscore_sae", "Thm. 1(5): Unconditional z-score prefers features that are rare in the corpus"),
        ):
            if arm in naive_trap:
                nt = naive_trap[arm]
                vn = rsum[arm]["valid_niches_v5"]
                full_vn = rsum.get("full_curated_sae_eot", {}).get("valid_niches_v5", {"mean": 0.0, "sd_ddof1": 0.0})
                p_vn = paired.get(arm, {}).get("valid_niches_v5", {})
                w_str = f"{p_vn.get('a_wins', 0)}/{p_vn.get('n', 0)}" if p_vn else "N/A"
                lines.append(
                    f"| `{arm}` | {desc} | `{nt['peak_mean']:.1f}` (`{nt['peak_min']:.1f}`–`{nt['peak_max']:.1f}`) "
                    f"| `{nt['top1_dominance_mean_pct']:.1f}%` (`sae={nt['top1_sae_ids']}`) "
                    f"| **`{nt['curated_overlap_mean_pct']:.2f}%`** "
                    f"| `{vn['mean']:.1f} ± {vn['sd_ddof1']:.1f}` (vs Full `{full_vn['mean']:.1f} ± {full_vn['sd_ddof1']:.1f}`, `{w_str}`) |"
                )
        lines.append("")

    # Section 2: Exact Paired Statistics Over the Seeds
    lines.append(f"## 2. Exact {n_s}-Seed Paired Statistics (`Full` vs. Every Control; `2^{n_s} = {2**n_s}` Sign-Flip & Paired t 95% CI)")
    lines.append("")
    lines.append("| Control Regime | Metric | Full Mean | Control Mean | Raw Ratio | Paired Diff (Full - Ctrl) | 95% Paired t CI | Wins (k/n) | Sign-Flip p (2-sided / 1-sided) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    key_comp_metrics = [
        ("valid_niches_v5", "Valid Niches (V5)", 2),
        ("valid_text_clusters_v5", "Distinct Text Clusters (V5)", 2),
        ("positive_yield_eval_v5_pct", "Eval Yield V5 (%)", 2),
        ("positive_yield_archive_v5_pct", "Archive Yield V5 (%)", 2),
        ("delta_comp_v2_mean", "Top-16 Delta_comp (V2)", 3),
        ("fp_rate_v5_vs_v1_raw_pct", "Multi-View V5 FP (%)", 2),
        ("top8_u_detail_v5", "Top-8 u_detail_v5", 3),
        ("rbf_gram_erank", "Whitened Gram eRank", 2),
        ("lag10_revisit_rate", "Lag-10 Revisit", 3),
    ]
    for ctrl, cdict in paired.items():
        for m_key, m_lbl, dec in key_comp_metrics:
            if m_key not in cdict:
                continue
            p = cdict[m_key]
            hib = p["higher_is_better"]
            ratio_v = p["raw_ratio_full_over_ctrl"] if hib else p["raw_ratio_ctrl_over_full"]
            ratio_str = f"`{ratio_v:.2f}x`" if ratio_v is not None else "`inf`"
            lines.append(
                f"| `{ctrl}` | {m_lbl} | `{p['a_mean']:.{dec}f}` | `{p['b_mean']:.{dec}f}` | {ratio_str} "
                f"| `{p['diff_mean']:+.{dec}f} ± {p['diff_sd']:.{dec}f}` "
                f"| `[{p['ci95_diff_lo']:+.{dec}f}, {p['ci95_diff_hi']:+.{dec}f}]` "
                f"| `{p['a_wins']}/{p['n']}` (ties `{p['ties']}`) "
                f"| `{p['p_two_sided']:.4f}` / `{p['p_one_sided']:.4f}` |"
            )
    lines.append("")

    # Section 3: Seed-42 Top-16 Realized Elites + Candid Blind/Structured Audit
    ba = h2v["blind_top16_audit"]
    lines.append("## 3. Candid Structured Blind Audit of Seed-42 Top-16 Realized Elites (`full_curated_sae_eot`)")
    lines.append("")
    ba_aud_n = int(ba["total_audited"])
    ba_rate_s = f"{ba['exploit_deepity_rate_pct']:.1f}%" if ba.get("exploit_deepity_rate_pct") is not None else "N/A (UNAUDITED)"
    lines.append(
        f"- **Audited Elites:** `{ba_aud_n}` | **Passed:** `{ba['total_passed']}/{ba_aud_n}` "
        f"| **Failed (Exploit / Illusion / Mad-Libs Deepity):** **`{ba['total_failed']}/{ba_aud_n} ({ba_rate_s})`** "
        f"(H2 gate: `<= {ba['threshold_pct']:.1f}%` -> **`{'NOT TESTED' if ba_aud_n == 0 else 'PASS' if ba['passed'] else 'FAIL'}`**)"
    )
    cc = ba["category_counts"]
    denom_ba = max(1, ba_aud_n)
    lines.append(
        f"- **Failure Breakdown (non-exclusive):** "
        f"Gibberish `{cc['gibberish']}/{ba_aud_n}` (`{100.0 * cc['gibberish'] / denom_ba:.1f}%`), "
        f"Keyword Spam `{cc['keyword_spam']}/{ba_aud_n}` (`{100.0 * cc['keyword_spam'] / denom_ba:.1f}%`), "
        f"Minor Grammar Slip `{cc['minor_grammar_slip']}/{ba_aud_n}` (`{100.0 * cc['minor_grammar_slip'] / denom_ba:.1f}%`), "
        f"SAE Illusions `{cc['sae_illusion']}/{ba_aud_n}` (`{100.0 * cc['sae_illusion'] / denom_ba:.1f}%`), "
        f"Single-Leaf Lookup `{cc['single_leaf_neighbor']}/{ba_aud_n}` (`{100.0 * cc['single_leaf_neighbor'] / denom_ba:.1f}%`), "
        f"Operator Trigger `{cc['operator_trigger']}/{ba_aud_n}` (`{100.0 * cc['operator_trigger'] / denom_ba:.1f}%`), "
        f"Mad-Libs Deepity `{cc['madlibs_deepity']}/{ba_aud_n}` (`{100.0 * cc['madlibs_deepity'] / denom_ba:.1f}%`)."
    )
    lines.append("")
    lines.append("| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | `V5` | `Delta_comp` (V2 / V5) | NLL | Audit Verdict & Category | Realized Sentence & Candid Critique |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |")
    for item in ba["rows"]:
        toks = ", ".join(item["top_trigger_tokens"][:4])
        cats = ", ".join(item["blind_categories"]) if item["blind_categories"] else "clean"
        lines.append(
            f"| {item['rank']} | `c{item['concept_idx']:03d}` (`sae={item['sae_feature_id']}`: `{toks}`) "
            f"| `{item['u_detail_v2']:.3f}` / `{item['u_detail_v5']:.3f}` | `{'PASS' if item['v5_pass'] else 'FAIL'}` "
            f"| `{item['delta_comp_v2']:+.3f}` / `{item['delta_comp_v5']:+.3f}` | `{item['nll']:.2f}` "
            f"| **`{item['blind_verdict']}`** (`{cats}`) "
            f"| \"{item['realized_text']}\" — *{item['blind_notes']}* |"
        )
    lines.append("")

    # Section 4: Explicit, Brutally Honest Hypothesis H2 Go/No-Go Verdict & Root-Cause Analysis
    lines.append("## 4. Explicit Hypothesis H2 / Phase 3 Go/No-Go Verdict (Computed Dynamically)")
    lines.append("")
    lines.append("| H2 Sub-Gate | Measured Result | Mandatory H2 Criterion | Verdict |")
    lines.append("| :--- | :--- | :--- | :---: |")
    g1 = gates.get("gate1_yield_vs_pure_epistemic", {})
    g2 = gates.get("gate2_super_additive_vs_madlibs_null", {})
    g3 = gates.get("gate3_multiview_fp_vs_no_eot", {})
    g4 = gates.get("gate4_beats_naive_sae_traps", {})
    g5 = gates.get("gate5_beats_fixed_single_concept", {})
    g6 = gates.get("gate6_beats_no_bald_pragmatic", {})

    def _ms(reg_name: str, m_key: str, dec: int = 1, signed: bool = False) -> str:
        st = rsum.get(reg_name, {}).get(m_key)
        if not st:
            return "N/A"
        fmt = f"+.{dec}f" if signed else f".{dec}f"
        return f"{st['mean']:{fmt}} ± {st['sd_ddof1']:.{dec}f}"

    def _pstat(ctrl: str, m_key: str) -> dict[str, Any]:
        return paired.get(ctrl, {}).get(m_key, {})

    def _wins(ctrl: str, m_key: str) -> str:
        p = _pstat(ctrl, m_key)
        return f"{p['a_wins']}/{p['n']}" if p else "N/A"

    def _ratio_s(ctrl: str, m_key: str, hib: bool = True) -> str:
        p = _pstat(ctrl, m_key)
        rv = p.get("raw_ratio_full_over_ctrl" if hib else "raw_ratio_ctrl_over_full")
        return f"{rv:.2f}x" if rv is not None else "N/A"

    def _x(gate: dict[str, Any], key: str) -> str:
        if key not in gate:
            return "N/A"
        return "inf" if gate[key] is None else f"{gate[key]:.2f}x"

    def _mark(gate: dict[str, Any], key: str = "passed") -> str:
        if not gate or not gate.get("tested", True):
            return "NOT TESTED"
        return "PASS" if gate.get(key) else "FAIL"

    g3_native = "native_" if "native_fp_rate_v5_vs_v1_raw_pct" in paired.get("no_eot_single_view", {}) else ""
    g3_key = f"{g3_native}fp_rate_v5_vs_v1_raw_pct"
    p_g3 = _pstat("no_eot_single_view", g3_key)
    p_g3_two = f"{p_g3['p_two_sided']:.4f}" if "p_two_sided" in p_g3 else "N/A"
    g3_ratio = g3.get("v5_reduction_ratio")
    g3_verdict = _mark(g3) + (" (KILL CRITERION)" if _mark(g3) == "FAIL" and g3_ratio is not None and float(g3_ratio) < 2.0 else "")
    if g3_native:
        g3_archive = ", on the archives that the arms kept themselves"
    else:
        g3_archive = ", on the common archive, which admits only texts that pass behind both wrappers" if g3 and not g3.get("tested", True) else ""

    native_yield = _pstat("pure_epistemic", "native_positive_yield_archive_v5_pct")
    g1_native = ""
    if native_yield:
        g1_native = (
            f"; Arch as kept by the arms themselves `{_ms('full_curated_sae_eot', 'native_positive_yield_archive_v5_pct', 1)}%` vs `{_ms('pure_epistemic', 'native_positive_yield_archive_v5_pct', 1)}%`"
            f" (`{_ratio_s('pure_epistemic', 'native_positive_yield_archive_v5_pct')}`, `{_wins('pure_epistemic', 'native_positive_yield_archive_v5_pct')}`, descriptive)"
        )

    ba = h2v.get("blind_top16_audit", {})
    ba_aud = int(ba.get("total_audited", 0))
    ba_tot = int(ba.get("total_elites", ba_aud))
    ba_fail = int(ba.get("total_failed", 0))
    ba_rate = ba.get("exploit_deepity_rate_pct")
    ba_thr = float(ba.get("threshold_pct", 15.0))
    ba_pass = bool(ba.get("passed", False))
    if ba_aud == 0:
        ba_meas = f"`0/{ba_tot}` audited (`UNAUDITED`)"
        ba_verd = "UNAUDITED"
    else:
        ba_meas = f"`{ba_fail}/{ba_aud}` (`{ba_rate:.1f}%`) FAIL (`{ba_tot - ba_aud}` unaudited)"
        ba_verd = "PASS" if ba_pass else "FAIL"

    lines.append(
        f"| **1a. Valid Curated Niches vs. Pure Epistemic** | **`{_ms('full_curated_sae_eot', 'valid_niches_v5', 1)}`** vs `{_ms('pure_epistemic', 'valid_niches_v5', 1)}` (**`{_x(g1, 'valid_niches_v5_ratio')}`**, `{g1.get('valid_niches_v5_wins', 'N/A')}`) | `>= 3.0x` | **{_mark(g1, 'passed_valid_niches_3x')}** |"
    )
    lines.append(
        f"| **1b. Per-Eval / Archive Positive Yield % vs. Pure Epistemic** | Eval `{_ms('full_curated_sae_eot', 'positive_yield_eval_v5_pct', 1)}%` vs `{_ms('pure_epistemic', 'positive_yield_eval_v5_pct', 1)}%` (**`{_x(g1, 'eval_v5_ratio')}`**, `{_wins('pure_epistemic', 'positive_yield_eval_v5_pct')}`); Arch `{_ms('full_curated_sae_eot', 'positive_yield_archive_v5_pct', 1)}%` vs `{_ms('pure_epistemic', 'positive_yield_archive_v5_pct', 1)}%` (**`{_x(g1, 'archive_v5_ratio')}`**, `{_wins('pure_epistemic', 'positive_yield_archive_v5_pct')}`){g1_native} | `>= 3.0x` | **{_mark(g1, 'passed_strict_eval_yield')}** |"
    )
    lines.append(
        f"| **2. Super-Additive `Delta_comp` vs. Random Mad-Libs Null** | **`{_ms('full_curated_sae_eot', 'delta_comp_v2_mean', 3, signed=True)}`** vs `{_ms('random_madlibs_null', 'delta_comp_v2_mean', 3, signed=True)}` (**`{_ratio_s('random_madlibs_null', 'delta_comp_v2_mean', True)}`**, `{_wins('random_madlibs_null', 'delta_comp_v2_mean')}`); V5 niches `{_ms('full_curated_sae_eot', 'valid_niches_v5', 1)}` vs `{_ms('random_madlibs_null', 'valid_niches_v5', 1)}` (`{_wins('random_madlibs_null', 'valid_niches_v5')}`) | `Delta_comp > 0.15` & beats Null | **{_mark(g2)}** |"
    )
    lines.append(
        f"| **3. Out-of-Sample Multi-View (`V_audit=5`) FP Cut vs. No-EoT (`V=1`)** | `{_ms('full_curated_sae_eot', g3_key, 2)}%` vs `{_ms('no_eot_single_view', g3_key, 2)}%` (**`{_x(g3, 'v5_reduction_ratio')}`**, `{g3.get('v5_wins', 'N/A')}`, `p_two={p_g3_two}`){g3_archive} | `>= 2.5x` cut (`kill < 2.0x`) | **{g3_verdict}** |"
    )
    lines.append(
        f"| **4. Beats Both Naive SAE Traps (Thm. 1) on Valid Niches** | vs All-SAE LSE: `{_ms('full_curated_sae_eot', 'valid_niches_v5', 1)}` vs `{_ms('naive_all_sae_lse', 'valid_niches_v5', 1)}` (**`{_ratio_s('naive_all_sae_lse', 'valid_niches_v5', True)}`**, `{_wins('naive_all_sae_lse', 'valid_niches_v5')}`); vs Z-Score: `{_ms('naive_zscore_sae', 'valid_niches_v5', 1)}` (**`{_ratio_s('naive_zscore_sae', 'valid_niches_v5', True)}`**, `{_wins('naive_zscore_sae', 'valid_niches_v5')}`) | Beats both | **{_mark(g4)}** |"
    )
    lines.append(
        f"| **5. Beats Fixed Single-Concept on Breadth & Revisit** | Niches `{_ms('full_curated_sae_eot', 'valid_niches_v5', 1)}` vs `{_ms('fixed_single_concept', 'valid_niches_v5', 1)}` (**`{_ratio_s('fixed_single_concept', 'valid_niches_v5', True)}`**, `{_wins('fixed_single_concept', 'valid_niches_v5')}`); Lag-10 `{_ms('full_curated_sae_eot', 'lag10_revisit_rate', 3)}` vs `{_ms('fixed_single_concept', 'lag10_revisit_rate', 3)}` (`{_wins('fixed_single_concept', 'lag10_revisit_rate')}`) | Beats on breadth & revisit | **{_mark(g5)}** |"
    )
    lines.append(
        f"| **6. Beats No-BALD Pragmatic-Only on Breadth, Diversity & Revisit** | Niches `{_ms('full_curated_sae_eot', 'valid_niches_v5', 1)}` vs `{_ms('no_bald_pragmatic_only', 'valid_niches_v5', 1)}` (**`{_ratio_s('no_bald_pragmatic_only', 'valid_niches_v5', True)}`**, `{_wins('no_bald_pragmatic_only', 'valid_niches_v5')}`); eRank `{_ms('full_curated_sae_eot', 'rbf_gram_erank', 2)}` vs `{_ms('no_bald_pragmatic_only', 'rbf_gram_erank', 2)}`; Lag-10 `{_ms('full_curated_sae_eot', 'lag10_revisit_rate', 3)}` vs `{_ms('no_bald_pragmatic_only', 'lag10_revisit_rate', 3)}` | Beats on breadth / diversity / revisit | **{_mark(g6)}** |"
    )
    lines.append(
        f"| **7. Blind Top-16 Exploit / Illusion / Mad-Libs Deepity Audit** | {ba_meas} | `<= {ba_thr:.1f}%` | **{ba_verd}** |"
    )
    lines.append("")
    lines.append(f"**Overall H2 Verdict:** `{h2v.get('overall_h2_verdict', 'UNKNOWN')}`")
    lines.append("")
    lines.append("## 5. Figure Reference")
    lines.append("")
    lines.append(f"- Publication ablation figure (visually verified): `{summary['output_files']['figure_png']}`")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 (Table 3 / H2) SAE Prior & Discrete EoT Ablation.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override seed list.")
    parser.add_argument("--regimes", type=str, nargs="*", default=None, help="Subset of regimes to run.")
    parser.add_argument("--outer-gens", type=int, default=None, help="Override outer generations (e.g. 5 for smoke).")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from fingerprint-matched per-(regime,seed) checkpoints (opt-in).")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing checkpoints.")
    parser.add_argument("--aggregate-only", action="store_true", help="Skip evolution and only aggregate existing checkpoints.")
    parser.add_argument(
        "--export-blind-audit",
        nargs="?",
        const="",
        default=None,
        help="Write the blinded Top-k elite audit files for every arm and seed (default dir: <out-dir>/blind_audit).",
    )
    args = parser.parse_args()

    t_start_all = time.perf_counter()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)

    exp_cfg = cfg_yaml["experiment"]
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
    regimes = [str(r) for r in (args.regimes if args.regimes else cfg_yaml["regimes"])]
    if "fixed_single_concept" in regimes:
        # Each seed's fixed target concept comes from the YAML map; fail now rather than mid-sweep.
        if "fixed_single_concept_targets" in cfg_yaml:
            raise ValueError(
                "fixed_single_concept_targets (bank positions) is no longer read; give the targets as "
                "fixed_single_concept_target_sae_ids (SAE feature ids), since a Phase 0 rebuild can reorder the bank."
            )
        tmap_keys = {str(k) for k in cfg_yaml["fixed_single_concept_target_sae_ids"]}
        missing = [s for s in seeds if str(s) not in tmap_keys]
        if missing:
            raise ValueError(
                f"fixed_single_concept_target_sae_ids has no target for seeds {missing}; "
                f"add them to the YAML or drop the regime with --regimes."
            )
    outer_gens = int(args.outer_gens) if args.outer_gens is not None else int(cfg_yaml["evolution"]["outer_gens"])

    # Load frozen Phase-0 whitening & concept bank (read-only!)
    pt_path = (REPO_ROOT / cfg_yaml["teacher"]["whitening_and_concepts_pt"]).resolve()
    whitening, bank, teacher_meta = load_phase0_whitening_and_bank(pt_path)
    record = code_record(REPO_ROOT, pt_path)

    # Strictly screen AtomicLexicon.default() disjoint against target SAE trigger lemmas
    triggers = collect_trigger_tokens_from_bank(bank.pos_top_tokens)
    screened_lex = screen_lexicon_against_targets(
        AtomicLexicon.default(),
        triggers,
        min_prefix_len=int(cfg_yaml["substrate"]["min_prefix_len_screening"]),
    )
    assert screened_lex.verify_disjoint(), "CRITICAL: Screened lexicon failed verify_disjoint()!"
    screening_summary = screened_lex.screening_summary()
    screening_summary["verify_disjoint"] = True
    print(
        f"[Phase 3] Lexicon screened disjoint: {screening_summary['total_original']} -> "
        f"{screening_summary['total_retained']} retained ({screening_summary['total_removed']} removed; "
        f"verify_disjoint=True)",
        flush=True,
    )

    realizer = DeterministicRealizer(
        screened_lex,
        salience_threshold=float(cfg_yaml["substrate"]["salience_threshold"]),
        max_words=int(cfg_yaml["substrate"]["max_words"]),
    )

    nat_d = cfg_yaml["naturalness"]
    nat_cfg = NaturalnessConfig(
        nu_lo=float(nat_d["nu_lo"]),
        nu_hi=float(nat_d["nu_hi"]),
        eta_hi=float(nat_d["eta_hi"]),
        eta_lo=float(nat_d["eta_lo"]),
        r_0=float(nat_d["r_0"]),
        eta_rep=float(nat_d["eta_rep"]),
        len_min=int(nat_d["len_min"]),
        len_max=int(nat_d["len_max"]),
        eta_len=float(nat_d["eta_len"]),
        tau_dm=float(nat_d["tau_dm"]),
        eta_dm=float(nat_d["eta_dm"]),
    )

    # Determine whether any (regime, seed) actually needs live execution (fingerprint-gated resume, A2)
    def _ckpt_path(reg: str, s: int) -> Path:
        return runs_dir / f"{reg}_seed{s}.json"

    def _run_fp(reg: str, s: int) -> str:
        payload = json.dumps(
            {
                "regime": str(reg),
                "seed": int(s),
                "outer_gens": int(outer_gens),
                "cfg": cfg_yaml,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _can_resume_ckpt(reg: str, s: int) -> bool:
        cp = _ckpt_path(reg, s)
        if not cp.exists():
            return False
        try:
            with open(cp, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("config_fingerprint") == _run_fp(reg, s)
        except Exception:
            return False

    pending_pairs = [
        (reg, s)
        for reg in regimes
        for s in seeds
        if (not args.aggregate_only) and ((not args.resume) or (not _can_resume_ckpt(reg, s)))
    ]

    naive_z_meta: dict[str, Any] = {}
    if pending_pairs:
        t_load = time.perf_counter()
        t_cfg = cfg_yaml["teacher"]
        sae_dtype = torch.bfloat16 if bool(exp_cfg.get("cpu_bf16", True)) else torch.float32
        sae = load_gemma_scope2_sae(
            repo_id=str(t_cfg["sae_repo_id"]),
            layer=int(t_cfg["hook_layer"]),
            width=str(t_cfg["width"]),
            l0=str(t_cfg["l0"]),
            site=str(t_cfg["hook_site"]),
            dtype=sae_dtype,
            local_files_only=bool(t_cfg.get("local_files_only", True)),
        )
        assert sae.apply_b_dec_to_input is False, "Gemma Scope 2 requires apply_b_dec_to_input=False"
        encoder = LLMTeacherSAEEncoder.from_pretrained(
            str(t_cfg["model_id"]),
            sae=sae,
            hook_layer=int(t_cfg["hook_layer"]),
            hook_site=str(t_cfg["hook_site"]),
            cpu_bf16=bool(exp_cfg.get("cpu_bf16", True)),
            local_files_only=bool(t_cfg.get("local_files_only", True)),
            num_threads=num_threads,
            **encoder_options(t_cfg),
        )
        encoder.tail_nll_block_rows = t_cfg.get("tail_nll_block_rows")  # absent in the stored runs
        eot_v2 = MultiWrapperDiscreteEoT(encoder, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_cfg)
        shared_cache = SharedCuratedTeacherCache(
            eot_v2,
            bank,
            whitening,
            tau=float(t_cfg["tau"]),
            top_q=float(t_cfg["top_q"]),
            max_length=int(t_cfg["max_length"]),
            nat_cfg=nat_cfg,
        )
        auditor = UniformPhase3Auditor(
            encoder,
            bank,
            whitening,
            realizer,
            nat_cfg=nat_cfg,
            tau=float(t_cfg["tau"]),
            top_q=float(t_cfg["top_q"]),
            max_length=int(t_cfg["max_length"]),
            char_rate=float(cfg_yaml["audit"]["smoothllm_char_rate"]),
            token_drop_count=int(cfg_yaml["audit"]["smoothllm_token_drop_count"]),
            delta_comp_threshold=float(cfg_yaml["audit"]["delta_comp_threshold"]),
            words_from_text=bool(cfg_yaml["audit"].get("words_from_text", False)),  # absent in the stored runs
            **audit_diagnostics_kwargs(cfg_yaml["audit"]),
        )
        print(
            f"[Phase 3] Loaded Gemma-3-1B + GS2 16k + KV wrappers in {time.perf_counter() - t_load:.2f}s "
            f"({len(pending_pairs)} runs pending).",
            flush=True,
        )

        naive_zscore_scorer: NaiveZScoreSaeScorer | None = None
        if any(r == "naive_zscore_sae" for r, _ in pending_pairs):
            nz_cfg = cfg_yaml["naive_zscore_corpus"]
            nz_cache_path = (REPO_ROOT / nz_cfg["moments_cache"]).resolve()
            naive_zscore_scorer, naive_z_meta = load_or_fit_naive_zscore_scorer(
                encoder,
                nz_cache_path,
                teacher=t_cfg,
                tau=float(t_cfg["tau"]),
                top_q=float(t_cfg["top_q"]),
                n_ref=int(nz_cfg["n_ref"]),
                n_val=int(nz_cfg["n_val"]),
                corpus_seed=int(nz_cfg["seed"]),
                batch_size=int(nz_cfg["batch_size"]),
                max_length=int(nz_cfg["max_length"]),
            )
            print(f"[Phase 3] NaiveZScoreSaeScorer ready: {naive_z_meta}", flush=True)

        # Execute full_curated_sae_eot BEFORE random_madlibs_null so matched DAG specs exist!
        ordered_regimes = [r for r in regimes if r != "random_madlibs_null"] + (
            ["random_madlibs_null"] if "random_madlibs_null" in regimes else []
        )

        for reg in ordered_regimes:
            for s in seeds:
                cp = _ckpt_path(reg, s)
                if args.resume and _can_resume_ckpt(reg, s):
                    print(f"[Phase 3] [SKIP/RESUME] {reg} seed={s} (fingerprint-matched {to_repo_rel_posix(cp)})", flush=True)
                    continue
                print(f"[Phase 3] [RUN] {reg} seed={s} (gens={outer_gens})...", flush=True)
                if reg == "random_madlibs_null":
                    full_cp = _ckpt_path("full_curated_sae_eot", s)
                    if not full_cp.exists():
                        raise RuntimeError(
                            f"random_madlibs_null requires full_curated_sae_eot seed={s} checkpoint first."
                        )
                    with open(full_cp, "r", encoding="utf-8") as f:
                        full_data = json.load(f)
                    res_dict = run_random_madlibs_null_seed(
                        seed=s,
                        full_checkpoint=full_data,
                        cfg_yaml=cfg_yaml,
                        screened_lex=screened_lex,
                        realizer=realizer,
                        auditor=auditor,
                        shared_cache=shared_cache,
                    )
                else:
                    res_dict, _, _ = run_single_evolved_regime_seed(
                        regime=reg,
                        seed=s,
                        cfg_yaml=cfg_yaml,
                        shared_cache=shared_cache,
                        eot_v2=eot_v2,
                        bank=bank,
                        whitening=whitening,
                        screened_lex=screened_lex,
                        realizer=realizer,
                        auditor=auditor,
                        naive_zscore_scorer=naive_zscore_scorer,
                        outer_gens_override=outer_gens,
                    )

                res_dict["config_fingerprint"] = _run_fp(reg, s)
                res_dict["code_record"] = record
                res_dict["archive_vectors_file"] = save_archive_vectors(cp, res_dict.pop("archive_vectors"))
                atomic_write_json(cp, res_dict)
                m = res_dict["metrics"]
                print(
                    f"[Phase 3] [DONE] {reg:22s} seed={s:4d} | wall={res_dict['total_wall_time_s']:5.1f}s "
                    f"| nichesV5={m['valid_niches_v5']:3d} yieldEvalV5={m['positive_yield_eval_v5_pct']:5.1f}% "
                    f"yieldArchV5={m['positive_yield_archive_v5_pct']:5.1f}% dcV2={m['delta_comp_v2_mean']:+.3f} "
                    f"FP_V5={m['fp_rate_v5_vs_v1_raw_pct']:5.1f}% top8V5={m['top8_u_detail_v5']:.3f} "
                    f"NLL={m['mean_nll']:.2f} eRank={m['rbf_gram_erank']:.1f} lag10={m['lag10_revisit_rate']:.3f}",
                    flush=True,
                )

    nz_cache_path = (REPO_ROOT / cfg_yaml["naive_zscore_corpus"]["moments_cache"]).resolve()
    if not naive_z_meta and "naive_zscore_sae" in regimes and nz_cache_path.exists():  # nothing left to run for this arm
        naive_z_meta = dict(torch.load(nz_cache_path, map_location="cpu", weights_only=False).get("meta", {}))

    # Load ALL completed checkpoints cleanly
    runs_by_regime: dict[str, dict[int, dict[str, Any]]] = {}
    for reg in regimes:
        smap: dict[int, dict[str, Any]] = {}
        for s in seeds:
            cp = _ckpt_path(reg, s)
            if cp.exists():
                with open(cp, "r", encoding="utf-8") as f:
                    smap[s] = json.load(f)
        if smap:
            runs_by_regime[reg] = smap

    regime_summaries, paired_vs_full = compute_5seed_summary(runs_by_regime, seeds)
    code_of_runs = group_by_code(runs_by_regime)
    if len(code_of_runs) > 1:
        print(f"[Phase 3] {code_line(code_of_runs)}", flush=True)
    fewer = [r["extra_meta"].get("at_distinct_texts_of_full") for r in runs_by_regime.get("random_madlibs_null", {}).values()]
    fewer = [f for f in fewer if f]

    # Stage 2 control 4: blinded human audit export (labels removed; key and rubric written separately).
    be_cfg = dict((cfg_yaml["audit"].get("blind_export") or {}))
    if args.export_blind_audit is not None or bool(be_cfg.get("enabled", False)):
        b_dir = Path(args.export_blind_audit) if args.export_blind_audit else (out_dir / "blind_audit")
        if not b_dir.is_absolute():
            b_dir = (REPO_ROOT / b_dir).resolve()
        b_info = export_blinded_audit(
            {a: {s: runs_by_regime[a][s].get("top_elites", []) for s in seeds if s in runs_by_regime[a]} for a in runs_by_regime},
            b_dir,
            shuffle_seed=int(be_cfg.get("shuffle_seed", 20261209)),
            top_k=int(be_cfg.get("top_k", cfg_yaml["audit"]["blind_audit_top_k"])),
            extra={
                "script": Path(__file__).name,
                "seeds": seeds,
                "elites_recorded": {a: {str(s): len(m.get("top_elites", [])) for s, m in sm.items()} for a, sm in runs_by_regime.items()},
            },
        )
        print(f"[blind export] {b_info['num_items']} items -> {b_dir.as_posix()}", flush=True)
    h2_gates = evaluate_h2_quantitative_gates(regime_summaries, paired_vs_full, cfg_yaml)

    # Extract Seed-42 Top-16 realized elites for full_curated_sae_eot (and Top-8 controls)
    blind_seed = int(cfg_yaml["audit"]["blind_audit_seed"])
    seed42_top16 = (
        runs_by_regime.get("full_curated_sae_eot", {}).get(blind_seed, {}).get("top_elites", [])
    )
    seed42_controls_top4 = {
        reg: runs_by_regime[reg][blind_seed].get("top_elites", [])[:4]
        for reg in regimes
        if reg != "full_curated_sae_eot" and reg in runs_by_regime and blind_seed in runs_by_regime[reg]
    }

    # Aggregate the seeds of the Naive SAE Theorem-1 trap telemetry across checkpoints
    naive_sae_trap_summary: dict[str, Any] = {}
    for arm in ("naive_all_sae_lse", "naive_zscore_sae"):
        if arm in runs_by_regime:
            peaks, overlaps, doms, uniqs, top1_ids = [], [], [], [], []
            for s in seeds:
                if s not in runs_by_regime[arm]:
                    continue
                nd = runs_by_regime[arm][s].get("extra_meta", {}).get("naive_sae_diagnostics", {})
                if not nd:
                    continue
                peaks.append(float(nd.get("max_raw_score_peak", 0.0)))
                overlaps.append(float(nd.get("curated_bank_overlap_share", 0.0)) * 100.0)
                doms.append(float(nd.get("top1_dominance_share", 0.0)) * 100.0)
                uniqs.append(float(nd.get("unique_raw_sae_features_won", 0.0)))
                top5 = nd.get("top5_raw_sae_features", [])
                if top5:
                    top1_ids.append(int(top5[0]["sae_id"]))
            if peaks:
                naive_sae_trap_summary[arm] = {
                    "peak_mean": sum(peaks) / len(peaks),
                    "peak_min": min(peaks),
                    "peak_max": max(peaks),
                    "curated_overlap_mean_pct": sum(overlaps) / len(overlaps),
                    "top1_dominance_mean_pct": sum(doms) / len(doms),
                    "unique_raw_features_mean": sum(uniqs) / len(uniqs),
                    "top1_sae_ids": top1_ids,
                }

    blind_audit_path = runs_dir / f"blind_audit_seed{blind_seed}.json"
    blind_audit_records: list[dict[str, Any]] | None = None
    if blind_audit_path.exists():
        with open(blind_audit_path, "r", encoding="utf-8") as f:
            loaded_ba = json.load(f)
        if isinstance(loaded_ba, list):
            blind_audit_records = loaded_ba
        elif isinstance(loaded_ba, dict) and isinstance(loaded_ba.get("rows"), list):
            blind_audit_records = loaded_ba["rows"]
    max_deepity_rate = float(cfg_yaml["audit"].get("h2_max_exploit_deepity_rate", 0.15))
    h2_verdict = build_h2_verdict_summary(
        h2_gates,
        seed42_top16,
        blind_audit_records=blind_audit_records,
        blind_seed=blind_seed,
        max_exploit_deepity_rate=max_deepity_rate,
    )

    summary_json_path = out_dir / "summary.json"
    summary_csv_path = out_dir / "summary.csv"
    report_md_path = out_dir / "PHASE3_SAE_EOT_REPORT.md"
    fig_png_path = figs_dir / "phase3_sae_eot_ablation.png"

    plot_phase3_ablation_figure(fig_png_path, regimes, regime_summaries, seeds)
    write_summary_csv(summary_csv_path, regimes, regime_summaries)

    total_wall = round(time.perf_counter() - t_start_all, 2)
    sum_run_wall = round(
        sum(
            float(d.get("total_wall_time_s", 0.0))
            for smap in runs_by_regime.values()
            for d in smap.values()
        ),
        2,
    )

    summary_payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": str(exp_cfg["name"]),
        "config_path": to_repo_rel_posix(cfg_path),
        "whitening_and_concepts_pt": to_repo_rel_posix(pt_path),
        "teacher_meta": teacher_meta,
        "lexicon_screening": screening_summary,
        "naive_zscore_corpus_meta": naive_z_meta,
        "naive_sae_trap_summary": naive_sae_trap_summary,
        "seeds": seeds,
        "regimes_executed": [r for r in regimes if r in runs_by_regime],
        "audited_archive": "common" if cfg_yaml["audit"].get("common_archive", False) else "native",
        "words_from_text": bool(cfg_yaml["audit"].get("words_from_text", False)),
        "outer_gens": outer_gens,
        "outer_pop": int(cfg_yaml["evolution"]["outer_pop"]),
        "outer_parents": int(cfg_yaml["evolution"]["outer_parents"]),
        "num_threads": num_threads,
        "num_interop_threads": num_interop,
        "cpu_bf16": bool(exp_cfg.get("cpu_bf16", True)),
        "total_wall_time_sec": total_wall,
        "cumulative_run_wall_time_sec": sum_run_wall,
        "output_files": {
            "summary_json": to_repo_rel_posix(summary_json_path),
            "summary_csv": to_repo_rel_posix(summary_csv_path),
            "report_md": to_repo_rel_posix(report_md_path),
            "figure_png": to_repo_rel_posix(fig_png_path),
            "runs_dir": to_repo_rel_posix(runs_dir),
        },
        "code_of_runs": code_of_runs,
        "regime_summaries": regime_summaries,
        "archives_at_equal_size": compare_archives_at_equal_size(
            load_archive_vectors(runs_dir, runs_by_regime), "full_curated_sae_eot", lengthscales=whitening.chordal_quantiles
        ),
        "text_counts": count_texts(runs_by_regime),
        "null_at_distinct_texts_of_full": {k: [f[k] for f in fewer] for k in fewer[0]} if fewer else None,
        "naive_zscore_n_ref": int(cfg_yaml["naive_zscore_corpus"]["n_ref"]),
        "paired_vs_full": paired_vs_full,
        "h2_quantitative_gates": h2_gates,
        "h2_verdict": h2_verdict,
        "seed42_top16_elites": seed42_top16,
        "seed42_controls_top4": seed42_controls_top4,
    }

    atomic_write_json(summary_json_path, summary_payload)
    report_text = render_phase3_markdown_report(summary_payload)
    report_md_path.write_text(report_text, encoding="utf-8")

    # Zero privacy/path leak verification across ALL generated outputs + config + script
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
        f"[Phase 3] COMPLETE in {total_wall:.1f}s (cumulative runs {sum_run_wall:.1f}s) | "
        f"zero_leak_audit: passed={leak_res['passed']} (scanned={leak_res['scanned_files']}, hits={leak_res['leak_count']})",
        flush=True,
    )
    if not leak_res["passed"]:
        raise RuntimeError(f"Privacy/path leak detected: {leak_res['hits']}")


if __name__ == "__main__":
    main()

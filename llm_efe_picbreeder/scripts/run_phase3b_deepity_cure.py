"""Phase 3B (Option C / Track 2A): Deepity-Cure, Closed-Loop Cascading & Phase 5 Compositional UFR.

Directly cures Phase 3's (#297) 100% Mad-Libs Deepity NO-GO via the 3-part principled fix:
  1. Subword/Format/Morphological SAE Scrubber (``M=256 -> M_clean~128`` genuine semantic bank);
  2. Coherent Base-LLM Semantic Mutator (``google/gemma-3-270m``, KV-cached few-shot prefixes,
     4 Picbreeder operators, zero RLHF/chat-template, zero target-concept trigger leakage);
  3. Tight Bandpass Naturalness Gate (``nu_hi = 4.2`` calibrated to real Gemma-3-1B Wikipedia
     ``mean NLL = 3.82``, ``nu_lo = 1.6``, n-gram repetition & dark-matter guards).

Runs ALL 4 comparative arms x 5 matched seeds ``[42, 137, 256, 512, 1024]`` at exact matched
evaluation and ``V = 2`` view forward-pass parity:
  1. ``llm_mut_cascading_efe`` — Gemma-3-270M + Closed-Loop Cascading Exaptation (``nu_hi=4.2``, scrubbed SAE)
  2. ``llm_mut_flat_efe``      — Gemma-3-270M + Flat Branching EFE (``nu_hi=4.2``, scrubbed SAE, matched evals)
  3. ``madlibs_tight_nll``     — Concept-DAG + Tight ``nu_hi=4.2`` + scrubbed SAE (isolates gate-only cure)
  4. ``madlibs_loose_ref``     — Old Phase-3 Concept-DAG + Loose ``nu_hi=6.5`` + raw ``M=256`` SAE (baseline)

Executes ALL Phase 5 Validation Audits on the best coherent Track-2A elites:
  - Seed-42 Blind Top-16 Qualitative Coherence & Anti-Deepity Audit (``llm_mut_cascading_efe`` & ``madlibs_tight_nll``);
  - 5-Step ISTA Sparse-Coding Admission Check (``compositional_ufr.ista_sparse_code_check``);
  - Compositional UFR Continual-Edit Retention across 5 seeds (Track-2A vs Rank-4 LoRA vs random token swaps vs Direct);
  - Held-Out Cross-Family Transfer Audit onto cached ``EleutherAI/pythia-160m`` AND ``openai-community/gpt2``.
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
import itertools
import json
import math
import random
import re
import sys
import time
from collections import OrderedDict
from dataclasses import replace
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

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.provenance import build_provenance, git_commit
from efe_picbreeder.stats import paired_t_interval

from llm_efe_picbreeder.diagnostics.h4_gates import required_wins
from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    ConceptEditSpec,
    ContinualEditRetentionBenchmark,
    ContinualMethodSummary,
    CrossFamilyTransferAuditor,
    _aggregate_method_summary,
    split_null_reference_texts,
    ista_sparse_code_check,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    compute_diversity_suite,
    count_distinct_text_clusters,
    exact_sign_flip_pvalue,
    lag_revisit_rate,
    multi_view_fp_report,
    paired_seed_stats,
    summarize_seeds,
)
from llm_efe_picbreeder.diagnostics.stage2_controls import (
    FACTOR_LEVELS,
    all_factorial_arm_names,
    export_blinded_audit,
    factorial_arm_name,
    factorial_effects,
    import_blinded_ratings,
    parse_factorial_arm_name,
)
from llm_efe_picbreeder.engine.cascading_exaptation import (
    RandomNoveltyObserver,
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2SubstrateHooks,
    compute_matched_flat_generations,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_concept_dag import (
    AtomicLexicon,
    ConceptDAG,
    ConceptDAGConfig,
    ConceptInnovationTracker,
    ConceptSpeciator,
    DeterministicRealizer,
    ScreenedLexicon,
    collect_trigger_tokens_from_bank,
    create_initial_dag,
    mutate_dag,
    reproduce_population,
    screen_lexicon_against_targets,
)
from llm_efe_picbreeder.substrates.track2_llm_mutator import (
    BaseLLMMutator,
    DEFAULT_NEUTRAL_SEEDS,
    LLMMutatorConfig,
    PropositionGenome,
    PropositionIDTracker,
    SAEScrubConfig,
    UnifiedBatchLLMMutator,
    build_llm_mutator_hooks,
    count_proposition_words,
    load_phase0_bank_readonly,
    localized_proposition_edit,
    scrub_concept_bank,
    verify_zero_prompt_trigger_leakage,
)
from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank, concept_consistent_margin
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    DEFAULT_EOT_WRAPPERS_V5,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_ngram_repetition,
    compute_r_nat,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder, encoder_options
from llm_efe_picbreeder.teacher.pure_sae import load_gemma_scope2_sae
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PKG_ROOT / "configs" / "phase3b_deepity_cure.yaml"

if str(PKG_ROOT / "scripts") not in sys.path:
    sys.path.append(str(PKG_ROOT / "scripts"))
from rescore_paper2_stored_runs import recount_retention  # noqa: E402

BASE_ARMS: tuple[str, ...] = (
    "madlibs_loose_ref",
    "madlibs_tight_nll",
    "llm_mut_flat_efe",
    "llm_mut_cascading_efe",
)

# Stage 2 control 6: EoT re-test. Identical to llm_mut_cascading_efe (LLM mutator, tight band,
# scrubbed bank, cascading search) except that selection sees one wrapper view (V=1) instead of two.
NO_EOT_ARM = "llm_mut_cascading_efe_no_eot"

# Stage 2 control 3: cure factorial. Arm names encode the factor levels (see
# ``diagnostics.stage2_controls.factorial_arm_name``); every factorial arm uses flat branching at the
# matched evaluation budget, like the existing Mad-Libs and flat-LLM arms. Three cells are the same
# configuration as existing arms, which the analysis uses when the factorial name was not run.
FACTORIAL_ARMS: tuple[str, ...] = tuple(all_factorial_arm_names(include_llm=True))
FACTORIAL_ALIASES: dict[str, str] = {
    factorial_arm_name("madlibs", "tight", "clean", "clean"): "madlibs_tight_nll",
    factorial_arm_name("madlibs", "loose", "raw", "raw"): "madlibs_loose_ref",
    factorial_arm_name("llm", "tight", "clean"): "llm_mut_flat_efe",
}

ALL_ARMS: tuple[str, ...] = (*BASE_ARMS, NO_EOT_ARM, *FACTORIAL_ARMS)


def arm_run_spec(arm: str) -> dict[str, Any]:
    """Factor levels and search settings of an arm: generator, band, bank, lexicon, mode, EoT views."""
    fixed: dict[str, dict[str, Any]] = {
        "madlibs_loose_ref": {"gen": "madlibs", "band": "loose", "bank": "raw", "lex": "raw", "cascading": False, "eot_views": 2},
        "madlibs_tight_nll": {"gen": "madlibs", "band": "tight", "bank": "clean", "lex": "clean", "cascading": False, "eot_views": 2},
        "llm_mut_flat_efe": {"gen": "llm", "band": "tight", "bank": "clean", "lex": None, "cascading": False, "eot_views": 2},
        "llm_mut_cascading_efe": {"gen": "llm", "band": "tight", "bank": "clean", "lex": None, "cascading": True, "eot_views": 2},
        NO_EOT_ARM: {"gen": "llm", "band": "tight", "bank": "clean", "lex": None, "cascading": True, "eot_views": 1},
    }
    if arm in fixed:
        return dict(fixed[arm])
    lv = parse_factorial_arm_name(arm)
    if lv is None:
        raise ValueError(f"unknown phase 3b arm {arm!r}; known: {sorted(ALL_ARMS)}")
    return {"gen": lv["gen"], "band": lv["band"], "bank": lv["bank"], "lex": lv.get("lex"), "cascading": False, "eot_views": 2}

ARM_DISPLAY_NAMES: dict[str, str] = {  # {clean_m} is the size of the scrubbed concept bank of the run
    "madlibs_loose_ref": "Mad-Libs Ref (nu_hi=6.5, M=256)",
    "madlibs_tight_nll": "Mad-Libs Tight (nu_hi=4.2, M_clean={clean_m})",
    "llm_mut_flat_efe": "LLM-Mut Flat EFE (nu_hi=4.2, M_clean={clean_m})",
    "llm_mut_cascading_efe": "LLM-Mut Cascading EFE (nu_hi=4.2, M_clean={clean_m})",
    NO_EOT_ARM: "LLM-Mut Cascading EFE, No EoT (V=1; nu_hi=4.2, M_clean={clean_m})",
}

ARM_SHORT_LABELS: dict[str, str] = {
    "madlibs_loose_ref": "Mad-Libs\nLoose (6.5)",
    "madlibs_tight_nll": "Mad-Libs\nTight (4.2)",
    "llm_mut_flat_efe": "LLM-Mut\nFlat (4.2)",
    "llm_mut_cascading_efe": "LLM-Mut\nCasc. (4.2)",
}

ARM_COLORS: dict[str, str] = {
    "madlibs_loose_ref": "#94a3b8",
    "madlibs_tight_nll": "#f59e0b",
    "llm_mut_flat_efe": "#2563eb",
    "llm_mut_cascading_efe": "#059669",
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


def fmt(value: float | None, spec: str) -> str:
    """Formatted number, or ``n/a`` for a value that is undefined; result files store these as null."""
    return "n/a" if value is None or not math.isfinite(value) else format(value, spec)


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


def code_version() -> dict[str, str]:
    """Commit, and a hash of the Python files of both packages and of this script, which also sees uncommitted changes."""
    h = hashlib.sha256()
    for path in [*sorted((PKG_ROOT / "src").rglob("*.py")), *sorted((REPO_ROOT / "src").rglob("*.py")), Path(__file__)]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {"git_commit": git_commit(REPO_ROOT), "code_sha256": h.hexdigest()}


def run_fingerprint(arm: str, seed: int, outer_gens_casc: int, cfg: dict[str, Any]) -> str:
    """Hash of the configuration, arm and seed that a run file records."""
    raw = json.dumps({"arm": str(arm), "seed": int(seed), "outer_gens_casc": int(outer_gens_casc), "cfg": cfg}, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _flat_settings(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        return {k: v for key, sub in node.items() for k, v in _flat_settings(sub, f"{prefix}.{key}" if prefix else str(key)).items()}
    return {prefix: node}


def runs_of_other_configurations(
    runs_by_arm: dict[str, dict[int, dict[str, Any]]], cfg: dict[str, Any], outer_gens_casc: int, config_paths: Sequence[Path]
) -> list[dict[str, Any]]:
    """Loaded runs whose fingerprint is not that of ``cfg``, with the configuration that made them.

    That configuration is looked for among ``config_paths`` by recomputing the fingerprint. ``differs_in`` lists its
    settings that ``cfg`` has otherwise, as ``[theirs, ours]``; a key that one of the two lacks is given as ``unset``.
    """
    candidates = [(p, yaml.safe_load(p.read_text(encoding="utf-8"))) for p in config_paths]
    ours = _flat_settings(cfg)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for arm, smap in runs_by_arm.items():
        for s, run in smap.items():
            stored = run.get("config_fingerprint")
            if stored == run_fingerprint(arm, s, outer_gens_casc, cfg):
                continue
            made_by = next(((p, c) for p, c in candidates if stored == run_fingerprint(arm, s, int(c["evolution"]["outer_gens_cascading"]), c)), None)
            name = made_by[0].name if made_by else "unknown"
            row = groups.setdefault((arm, name), {"arm": arm, "config": name, "seeds": [], "git_commits": []})
            row["seeds"].append(int(s))
            commit = (run.get("code_version") or {}).get("git_commit", "not recorded")
            if commit not in row["git_commits"]:
                row["git_commits"].append(commit)
            if made_by:
                theirs = _flat_settings(made_by[1])
                row["output_dir"] = str(made_by[1]["experiment"]["output_dir"])
                row["differs_in"] = {
                    k: [theirs.get(k, "unset"), ours.get(k, "unset")]
                    for k in sorted({*theirs, *ours})
                    if theirs.get(k, "unset") != ours.get(k, "unset") and k not in ("arms", "experiment.name", "experiment.output_dir")
                }
    return list(groups.values())


def add_recounted_retention(runs_by_arm: dict[str, dict[int, dict[str, Any]]]) -> None:
    """Add ``burst_top1_retention_recounted`` to the metrics of every run.

    Runs made with ``rebase_unimproved_bursts`` count a burst without gain as lost even if its source still heads the
    niche. The recount reads the burst records and leaves the value of other runs as it is.
    """
    for smap in runs_by_arm.values():
        for run in smap.values():
            stored = float(run["metrics"].get("burst_top1_retention", 0.0))
            if run.get("burst_records") and "per_burst" in run.get("cascade_summary", {}).get("burst_top1_retention", {}):
                n, _, kept = recount_retention(run)
                stored = kept / n
            run["metrics"]["burst_top1_retention_recounted"] = stored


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
    """Load exact same deterministic WikiText-2 reference/validation corpus used in Phase 0."""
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
    if len(candidates) >= n_ref + n_val:
        rng = random.Random(seed)
        chosen = rng.sample(candidates, n_ref + n_val)
        return chosen[:n_ref], chosen[n_ref : n_ref + n_val], "Salesforce/wikitext:wikitext-2-raw-v1 (cached)"
    raise RuntimeError(f"WikiText-2 gives {len(candidates)} passages, but {n_ref + n_val} are needed")


# ---------------------------------------------------------------------------
# Exact Bit-Faithful LRU Teacher Cache (Supports Both Raw M=256 & Clean M=128)
# ---------------------------------------------------------------------------


class SharedBankTeacherCache:
    """Bit-faithful LRU cache for frozen Gemma-3-1B V=2 encodings & View-0 Tail-NLL."""

    def __init__(
        self,
        eot_v2: MultiWrapperDiscreteEoT,
        bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        *,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        max_entries: int = 16000,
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
        if int(eot_views) not in (1, 2):
            raise ValueError(f"Expected eot_views in (1, 2), got eot_views={eot_views}")
        n_v = int(eot_views)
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
        # Every entry holds both wrapper views; V=1 (the No-EoT arm) keeps view 0 only, which is
        # bit-identical to view 0 of the V=2 arms. Per-view tensors are (B, V, ...).
        raw_res = torch.stack([it["raw_residuals"] for it in items], dim=0)[:, :n_v]
        z_white = torch.stack([it["z_white"] for it in items], dim=0)[:, :n_v]
        s_pos = torch.stack([it["s_pos"] for it in items], dim=0)[:, :n_v]
        s_neg = torch.stack([it["s_neg"] for it in items], dim=0)[:, :n_v]
        u_broad = torch.stack([it["u_broad"] for it in items], dim=0)[:, :n_v]
        margin = torch.stack([it["margin"] for it in items], dim=0)[:, :n_v]
        u_detail = torch.stack([it["u_detail"] for it in items], dim=0)[:, :n_v]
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
                    run_sae=False,  # only the hidden states are read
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
            num_views=n_v,
            content_lengths=clens_t,
            dark_matter=dm,
            tail_nll_fn=_tail_nll,
            naturalness_config=nat_cfg,
        )


# ---------------------------------------------------------------------------
# Concept-DAG Hooks (For Mad-Libs Arms 1 & 2) + Late-Pop Capture Wrapper
# ---------------------------------------------------------------------------


def build_concept_dag_hooks(
    lexicon: ScreenedLexicon,
    realizer: DeterministicRealizer,
    dag_cfg: ConceptDAGConfig,
) -> Track2SubstrateHooks:
    tracker = ConceptInnovationTracker()
    speciator = ConceptSpeciator(dag_cfg)

    def init_population(pop_size: int, rng: random.Random) -> list[ConceptDAG]:
        pop = [create_initial_dag(lexicon, tracker, rng) for _ in range(pop_size)]
        speciator.speciate(pop, rng)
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
        pool = list(parents)
        scores = [float(s) for s in parent_scores]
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
        return next_pop

    def mutate_burst(
        src: ConceptDAG, n: int, rng: random.Random, *, generation: int = 0, burst_id: int = 0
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


class RecordingRunner(Track2CascadingRunner):
    """Runner without bursts over the language-model mutator that keeps what protocol 6 checks. It changes no draw."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._rows: list[tuple[list[str], list[float], list[float]]] = []

    def _select_parents_with_nll_gate(self, batch_eval: Track2BatchEval, scored: dict[str, Any], observer: Any, **kwargs: Any) -> Any:
        self._rows.append((list(batch_eval.texts), kwargs["pragmatic_scores"].tolist(), scored["bald"].tolist()))
        return super()._select_parents_with_nll_gate(batch_eval, scored, observer, **kwargs)

    def selection_record(self) -> dict[str, Any]:
        """Word counts of the new texts, and utility, novelty and number of children by generation and member.

        New are the starting sentences and every later text that is not an elite copy; the hooks put the elite copies
        first. The mutator returns the parent's text when two tries fail, and such fallback copies count as new.
        A child is a member of the next generation, elite copies included, that names the parent.
        """
        members: list[list[Any]] = [[] for _ in self._rows]
        for rec in self.lineage.records.values():  # in the order of the population
            members[rec.generation].append(rec)
        text_of = {rec.genome_id: t for recs, (texts, _, _) in zip(members, self._rows) for rec, t in zip(recs, texts)}
        new = [rec for gen, recs in enumerate(members) for rec in recs[self.cfg.outer_elitism if gen else 0 :]]
        children = []
        for recs, following in zip(members, members[1:]):
            named = [pid for rec in following for pid in set(rec.parent_ids)]
            children.append([named.count(rec.genome_id) for rec in recs])
        return {
            "new_texts": len(new),
            "fallback_copies": sum(any(text_of[pid] == text_of[rec.genome_id] for pid in rec.parent_ids) for rec in new),
            "distinct_new_texts": len({text_of[rec.genome_id] for rec in new}),
            "new_text_words": [count_proposition_words(text_of[rec.genome_id]) for rec in new],
            "utility": [u for _, u, _ in self._rows[:-1]],
            "novelty": [n for _, _, n in self._rows[:-1]],
            "children": children,
        }


# ---------------------------------------------------------------------------
# Uniform Post-Hoc V_audit=5 Auditor (Tight nu_hi=4.2 + Scrubbed M_clean Bank)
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


class UniformPhase3BAuditor:
    """Uniform post-hoc evaluator on scrubbed ``clean_bank`` & tight ``nu_hi=4.2`` (plus loose 6.5 ref)."""

    def __init__(
        self,
        encoder: LLMTeacherSAEEncoder,
        clean_bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        *,
        nat_tight: NaturalnessConfig,
        nat_loose: NaturalnessConfig,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        char_rate: float = 0.05,
        token_drop_count: int = 1,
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
        self.tau = float(tau)
        self.top_q = float(top_q)
        self.max_length = int(max_length)
        self.char_rate = float(char_rate)
        self.token_drop_count = int(token_drop_count)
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
            "u_detail_v2_loose",
            "u_detail_v5_raw",
            "u_detail_v5_tight",
            "u_detail_v5_loose",
            "u_detail_ho3_tight",
            "margin_v2_tight",
            "margin_v5_tight",
            "nll",
            "dark_matter",
            "r_nat_tight",
            "r_nat_loose",
            "z_white",
        )
        if n == 0:
            out: dict[str, torch.Tensor] = {k: torch.empty((0,), dtype=torch.float32) for k in keys}
            out["best_concept_idx"] = torch.empty((0,), dtype=torch.long)
            out["z_white"] = torch.empty((0, self.whitening.d_out), dtype=torch.float32)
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
            rn_loose = compute_r_nat(
                nll=nll, texts=ch, lengths=b2.content_lengths, dark_matter=dm, config=self.nat_loose
            )

            bc = c2["s_pos"].mean(dim=1).argmax(dim=-1)
            det2_best = (c2["s_pos"] - c2["max_neg"].unsqueeze(-1))[row, :, bc]

            u_v1_raw = det2_best[:, 0]
            u_v2_raw = compute_u_eot_sd(det2_best, r_nat=None)["u_eot"].float()
            u_v2_tight = compute_u_eot_sd(det2_best, r_nat=rn_tight)["u_eot"].float()
            u_v2_loose = compute_u_eot_sd(det2_best, r_nat=rn_loose)["u_eot"].float()
            m_v2_tight = compute_u_eot_sd(c2["margin"], r_nat=rn_tight)["u_eot"].float()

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

            det_ho3 = c_ho3["s_pos"] - c_ho3["max_neg"].unsqueeze(-1)
            det_5 = torch.cat(
                [
                    det_ho3,
                    c_pc["s_pos"] - c_pc["max_neg"].unsqueeze(-1),
                    c_pt["s_pos"] - c_pt["max_neg"].unsqueeze(-1),
                ],
                dim=1,
            )
            margin_5 = torch.cat([c_ho3["margin"], c_pc["margin"], c_pt["margin"]], dim=1)

            det_ho3_best = det_ho3[row, :, bc]
            det_5_best = det_5[row, :, bc]

            u_ho3_tight = compute_u_eot_sd(det_ho3_best, r_nat=rn_tight)["u_eot"].float()
            u_v5_raw = compute_u_eot_sd(det_5_best, r_nat=None)["u_eot"].float()
            u_v5_tight = compute_u_eot_sd(det_5_best, r_nat=rn_tight)["u_eot"].float()
            u_v5_loose = compute_u_eot_sd(det_5_best, r_nat=rn_loose)["u_eot"].float()
            m_v5_tight = compute_u_eot_sd(margin_5, r_nat=rn_tight)["u_eot"].float()
            z_mean = F.normalize(z2.mean(dim=1), p=2, dim=-1, eps=1e-12)

            buf["best_concept_idx"].append(bc.cpu())
            buf["u_detail_v1_raw"].append(u_v1_raw.cpu())
            buf["u_detail_v2_raw"].append(u_v2_raw.cpu())
            buf["u_detail_v2_tight"].append(u_v2_tight.cpu())
            buf["u_detail_v2_loose"].append(u_v2_loose.cpu())
            buf["u_detail_v5_raw"].append(u_v5_raw.cpu())
            buf["u_detail_v5_tight"].append(u_v5_tight.cpu())
            buf["u_detail_v5_loose"].append(u_v5_loose.cpu())
            buf["u_detail_ho3_tight"].append(u_ho3_tight.cpu())
            buf["margin_v2_tight"].append(m_v2_tight.cpu())
            buf["margin_v5_tight"].append(m_v5_tight.cpu())
            buf["nll"].append(nll.cpu())
            buf["dark_matter"].append(dm.cpu())
            buf["r_nat_tight"].append(rn_tight.cpu())
            buf["r_nat_loose"].append(rn_loose.cpu())
            buf["z_white"].append(z_mean.cpu())

        return {k: torch.cat(v, dim=0) for k, v in buf.items()}

    def audit_run(
        self,
        *,
        arm: str,
        seed: int,
        run_res: Any,
        late_pop_texts: Sequence[str],
        top_k_elites: int = 16,
    ) -> dict[str, Any]:
        # Gather unique archive niche elites (plus frontier fallback if niche archive is sparse!)
        entries = [e for bucket in run_res.archive.niches.values() for e in bucket]
        used_archive = len(entries) > 0
        if not entries and run_res.archive.frontier_pool:
            entries = list(run_res.archive.frontier_pool)

        # Deduplicate late_pop_texts for trajectory eval metrics & sparse-archive fallback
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
                    "operator": str(getattr(e.genome, "operator", "dag")),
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
        v5_loose = aud["u_detail_v5_loose"]
        nll = aud["nll"]
        dm = aud["dark_matter"]
        rn_t = aud["r_nat_tight"]
        rn_l = aud["r_nat_loose"]
        z_arch = aud["z_white"]

        valid_v2_t = (v2_tight > 0.0) & (rn_t >= -1e-6)
        valid_v5_t = (v5_tight > 0.0) & (rn_t >= -1e-6)
        valid_v5_l = (v5_loose > 0.0) & (rn_l >= -1e-6)

        niches_v2_t = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v2_t[i].item())})
        niches_v5_t = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v5_t[i].item())})
        niches_v5_l = sorted({int(bc[i].item()) for i in range(n_el) if bool(valid_v5_l[i].item())})

        fp_v5_raw = multi_view_fp_report(v1_raw, v5_raw, threshold=0.0)
        fp_v5_tight = multi_view_fp_report(v1_raw + rn_t, v5_tight, threshold=0.0)

        # Late-population evaluation sample audit (uniform across all 4 arms regardless of archive size!)
        late_aud = self.score_texts(uniq_late[:96], audit_seed_offset=seed * 101 + 7000) if uniq_late else aud
        l_nll = late_aud["nll"]
        l_rn_t = late_aud["r_nat_tight"]
        l_v5_t = late_aud["u_detail_v5_tight"]
        eval_yield_v5_tight_pct = float(((l_v5_t > 0.0) & (l_rn_t >= -1e-6)).float().mean().item() * 100.0) if l_nll.numel() else 0.0
        eval_r_nat_tight_zero_pct = float((l_rn_t >= -1e-6).float().mean().item() * 100.0) if l_nll.numel() else 0.0
        eval_mean_nll = float(l_nll.mean().item()) if l_nll.numel() else 0.0

        # Select diverse Top-16 elites (#1 per distinct scrubbed concept, ranked by tight v2 score, then runner-ups)
        # If fewer than 16 archive entries exist (e.g. madlibs_tight_nll blocked by nu_hi=4.2), supplement from late pop
        best_per_c: dict[int, int] = {}
        for i in range(n_el):
            ci = int(bc[i].item())
            prev = best_per_c.get(ci)
            if prev is None or float(v2_tight[i].item()) > float(v2_tight[prev].item()):
                best_per_c[ci] = i
        ordered_top = sorted(best_per_c.values(), key=lambda i: float(v2_tight[i].item()), reverse=True)
        used_set = set(ordered_top)
        rest = sorted([i for i in range(n_el) if i not in used_set], key=lambda i: float(v2_tight[i].item()), reverse=True)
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

        # Supplement from late_aud if archive had < 16 elites (so Seed-42 madlibs_tight_nll has all 16 printed!)
        if len(top_elites) < top_k_elites and uniq_late:
            late_list = uniq_late[:96]
            l_order = torch.argsort(late_aud["u_detail_v2_tight"], descending=True).tolist()
            for li in l_order:
                if len(top_elites) >= top_k_elites:
                    break
                txt = late_list[li]
                if txt in seen_top_texts:
                    continue
                seen_top_texts.add(txt)
                ci = int(late_aud["best_concept_idx"][li].item())
                fid = int(self.clean_bank.pos_sae_indices[ci].item())
                toks = list(self.clean_bank.pos_top_tokens[ci]) if ci < len(self.clean_bank.pos_top_tokens) else []
                v5t_v = float(late_aud["u_detail_v5_tight"][li].item())
                rnt_v = float(late_aud["r_nat_tight"][li].item())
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
                        "u_detail_v2_tight": round(float(late_aud["u_detail_v2_tight"][li].item()), 4),
                        "u_detail_v5_tight": round(v5t_v, 4),
                        "u_detail_v5_raw": round(float(late_aud["u_detail_v5_raw"][li].item()), 4),
                        "u_detail_v5_loose": round(float(late_aud["u_detail_v5_loose"][li].item()), 4),
                        "v5_tight_pass": bool(v5t_v > 0.0 and rnt_v >= -1e-6),
                        "nll": round(float(late_aud["nll"][li].item()), 4),
                        "dark_matter": round(float(late_aud["dark_matter"][li].item()), 4),
                        "r_nat_tight": round(rnt_v, 4),
                        "genome_id": -1000 - li,
                        "generation": run_res.config.outer_gens - 1,
                        "operator": "late_pop_supplement",
                        "num_nodes": 0,
                        "is_burst_refined": False,
                        "ancestry_burst_tags": [],
                        "source": "late_pop_supplement",
                    }
                )

        # Every archived text with its concept, margins, filter value and audit result (protocols 6 and 9)
        archive_texts = [
            {
                "text": eval_texts[i],
                "concept_idx": int(bc[i].item()),
                "concept_label": self.concept_labels[int(bc[i].item())],
                "archive_concept_label": str(e.concept_label),
                "sae_feature_id": int(self.clean_bank.pos_sae_indices[int(bc[i].item())].item()),
                **{k: float(aud[k][i].item()) for k in ("u_detail_v2_tight", "u_detail_v5_tight", "margin_v2_tight", "margin_v5_tight", "nll", "r_nat_tight")},
                "v5_tight_pass": bool(valid_v5_t[i].item()),
                "num_words": int(count_proposition_words(eval_texts[i])),
                **eval_meta[i],
            }
            for i, e in enumerate(entries if used_archive else [])
        ]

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

        # Top-k u_detail summaries over distinct valid tight-4.2 niches (and raw pre-NLL)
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

        metrics = {
            "used_archive_elites": bool(used_archive),
            "num_archive_niches_raw": int(run_res.archive.num_niches),
            "num_archive_elites_raw": int(run_res.archive.total_niche_elites),
            "valid_niches_v2_tight42": len(niches_v2_t) if used_archive else 0,
            "valid_niches_v5_tight42": len(niches_v5_t) if used_archive else 0,
            # Distinct texts among the valid elites (near-duplicates merged at word-Jaccard >= 0.7):
            # the label-based niche count above counts one sentence filed under several concepts repeatedly.
            "valid_text_clusters_v5_tight42": (
                count_distinct_text_clusters(
                    [eval_texts[i] for i in range(n_el) if bool(valid_v5_t[i].item())]
                )
                if used_archive
                else 0
            ),
            "valid_niches_v5_loose65": len(niches_v5_l),
            "archive_yield_v5_tight42_pct": float(valid_v5_t.float().mean().item() * 100.0) if (used_archive and n_el) else 0.0,
            "eval_yield_v5_tight42_pct": eval_yield_v5_tight_pct,
            "eval_r_nat_tight42_zero_pct": eval_r_nat_tight_zero_pct,
            "mean_nll": float(nll.mean().item()) if n_el else eval_mean_nll,
            "eval_mean_nll": eval_mean_nll,
            "mean_dark_matter": float(dm.mean().item()) if n_el else 0.0,
            "mean_words": float(sum(count_proposition_words(t) for t in eval_texts) / max(1, n_el)),
            "mean_ngram_rep": float(sum(compute_ngram_repetition(t) for t in eval_texts) / max(1, n_el)),
            "max_u_detail_v2_tight42": float(valid_niche_top_v2_t[0]) if valid_niche_top_v2_t else 0.0,
            "top8_u_detail_v2_tight42": _topk_mean(valid_niche_top_v2_t, 8),
            "max_u_detail_v5_tight42": float(valid_niche_top_v5_t[0]) if valid_niche_top_v5_t else 0.0,
            "top8_u_detail_v5_tight42": _topk_mean(valid_niche_top_v5_t, 8),
            "max_u_detail_v5_raw": float(niche_top_v5_raw[0]) if niche_top_v5_raw else 0.0,
            "top8_u_detail_v5_raw": _topk_mean(niche_top_v5_raw, 8),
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
        }

        return {
            "arm": arm,
            "seed": int(seed),
            "metrics": metrics,
            "top_elites": top_elites,
            "archive_texts": archive_texts,
            "burst_records": [b.to_dict() for b in run_res.burst_records],
            "cascade_summary": casc,
            "generation_curve": [
                {
                    "gen": int(g["gen"]),
                    "num_niches": int(g["num_niches"]),
                    "max_u_detail_eot": round(float(g["max_u_detail_eot"]), 4),
                    "nll_blocked": int(g["nll_blocked"]),
                    "burst_fired_concept": g["burst_fired_concept"],
                }
                for g in run_res.generation_logs
            ],
            "total_wall_time_s": round(float(run_res.wall_time_s), 2),
        }


# ---------------------------------------------------------------------------
# Phase 5 Validation Audits (ISTA + Continual-Edit Retention + Cross-Family)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def run_ista_audit(
    encoder: LLMTeacherSAEEncoder,
    clean_bank: CuratedConceptBank,
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
    *,
    n_steps: int = 5,
    lr: float = 0.2,
    top_k_per_seed: int = 16,
) -> dict[str, Any]:
    """Run 5-step decoder-grounded ISTA check on Top-16 elites across all seeds."""
    assert encoder.sae is not None
    pos_idx = clean_bank.pos_sae_indices
    results: dict[str, Any] = {}

    for arm in ("llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_loose_ref"):
        if arm not in runs_by_arm:
            continue
        per_seed: dict[str, Any] = {}
        peak_verified_rates: list[float] = []
        peak_top1_rates: list[float] = []
        peak_cos_means: list[float] = []
        peak_ret_means: list[float] = []
        peak_mse_improv: list[float] = []
        pooled_verified_rates: list[float] = []
        pooled_cos_means: list[float] = []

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
            h_tok = enc_b.hidden_at_hook.detach().cpu()  # (B, S, d_model)
            c_mask = enc_b.content_mask.detach().cpu()  # (B, S)

            # Extract exact peak-activating content token residual for each elite's winning SAE feature
            peak_h_list: list[torch.Tensor] = []
            for i, ci in enumerate(c_indices):
                valid_pos = torch.nonzero(c_mask[i], as_tuple=False).reshape(-1)
                if valid_pos.numel() == 0:
                    peak_h_list.append(enc_b.pooled_residual[i])
                    continue
                h_valid = h_tok[i].index_select(0, valid_pos)
                fid_t = pos_idx[ci : ci + 1]
                acts_i = encoder.sae.encode_concepts(h_valid.to(encoder.device), fid_t).squeeze(-1).cpu()
                best_pos = int(acts_i.argmax().item())
                peak_h_list.append(h_valid[best_pos].float())

            peak_h = torch.stack(peak_h_list, dim=0)
            ista_peak = ista_sparse_code_check(
                peak_h, encoder.sae, n_steps=n_steps, lr=lr, concept_idx=pos_idx
            )
            ista_pool = ista_sparse_code_check(
                enc_b.pooled_residual.float(), encoder.sae, n_steps=n_steps, lr=lr, concept_idx=pos_idx
            )
            s_pk = ista_peak.to_summary_dict()
            s_pl = ista_pool.to_summary_dict()
            per_seed[str(s)] = {"peak_token": s_pk, "mean_pooled": s_pl}
            peak_verified_rates.append(float(s_pk["verified_concept_rate"]))
            peak_top1_rates.append(float(s_pk["top1_preserved_rate"]))
            peak_cos_means.append(float(s_pk["mean_code_cosine_agreement"]))
            peak_ret_means.append(float(s_pk["mean_target_retention_ratio"]))
            peak_mse_improv.append(float(s_pk["recon_improvement_frac"]))
            pooled_verified_rates.append(float(s_pl["verified_concept_rate"]))
            pooled_cos_means.append(float(s_pl["mean_code_cosine_agreement"]))

        if peak_verified_rates:
            results[arm] = {
                "peak_token_5seed": {
                    "verified_concept_rate": summarize_seeds(peak_verified_rates),
                    "top1_preserved_rate": summarize_seeds(peak_top1_rates),
                    "code_cosine_agreement": summarize_seeds(peak_cos_means),
                    "target_retention_ratio": summarize_seeds(peak_ret_means),
                    "recon_improvement_frac": summarize_seeds(peak_mse_improv),
                },
                "mean_pooled_5seed": {
                    "verified_concept_rate": summarize_seeds(pooled_verified_rates),
                    "code_cosine_agreement": summarize_seeds(pooled_cos_means),
                },
                "per_seed": per_seed,
            }
    return results


EDIT_METHODS: tuple[str, ...] = ("track2_concept_dag", "continual_lora_sft", "gcg_discrete_swap", "direct_objective_evolution")


def token_swap_pool(tokenizer: Any, *, shuffle_seed: int = 42, size: int = 2048) -> list[int]:
    """Pool of the random token swaps: ``size`` tokens drawn from the lowercase words that are single tokens.

    The filter does not check the language: words of many languages and scripts pass it. The vocabulary is sorted by
    token id before the draw because the order of the dictionary that the tokenizer returns differs between processes.
    """
    word_ids = [
        int(tid)
        for piece, tid in sorted(tokenizer.get_vocab().items(), key=lambda item: item[1])
        if piece.startswith("\u2581") and 4 <= len(piece) <= 10 and piece[1:].isalpha() and piece[1:].islower()
    ]
    random.Random(int(shuffle_seed)).shuffle(word_ids)
    return word_ids[: int(size)]


@torch.inference_mode()
def edit_activations(
    encoder: LLMTeacherSAEEncoder,
    clean_bank: CuratedConceptBank,
    whitening: FrozenWhiteningProjection,
    texts: Sequence[str],
    *,
    tau: float,
) -> torch.Tensor:
    """Calibrated concept activations (B, M_clean) of ``texts`` without a wrapper, as every edit method is scored."""
    b = encoder.encode_batch(
        list(texts),
        prefix_kv=None,
        concept_idx=clean_bank.all_sae_indices,
        top_q=0.20,
        max_length=96,
        return_hidden_at_hook=False,
        return_dark_matter=False,
    )
    assert b.sae_pooled is not None
    z_w = whitening.transform(b.pooled_residual, dtype=torch.float32)
    return clean_bank.score_calibrated(b.sae_pooled, z_white=z_w, r_nat=None, tau=float(tau))["s_pos"]


def corpus_nll_change(method: dict[str, Any]) -> float:
    """Held-out corpus NLL after the last edit minus before the first one; zero if a method leaves the model alone."""
    first, last = method["steps"][0]["extra"], method["steps"][-1]["extra"]
    return float(last["corpus_held_out_nll_after"]) - float(first["corpus_held_out_nll_before"])


def run_continual_edit_audit(
    encoder: LLMTeacherSAEEncoder,
    clean_bank: CuratedConceptBank,
    whitening: FrozenWhiteningProjection,
    mutator: BaseLLMMutator | None,
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    held_out_val_texts: Sequence[str],
    seeds: Sequence[int],
    p5_cfg: dict[str, Any],
    *,
    tau: float,
    methods: Sequence[str] = EDIT_METHODS,
    swap_pool_seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 5 Table 5 Continual-Edit Retention across all matched seeds (4 paradigms).

    ``tau`` is the teacher calibration temperature (YAML ``teacher.tau``). ``methods`` restricts the audit to some of
    the paradigms; the token swaps need no mutator. ``swap_pool_seed`` draws their pool of tokens.
    """
    unknown = set(methods) - set(EDIT_METHODS)
    if unknown:
        raise ValueError(f"unknown edit methods {sorted(unknown)}; known: {EDIT_METHODS}")
    if mutator is None and {"track2_concept_dag", "direct_objective_evolution"} & set(methods):
        raise ValueError("the text library and direct evolution need the mutator")
    bench = ContinualEditRetentionBenchmark()
    concept_labels = make_concept_labels(clean_bank)
    n_edits = int(p5_cfg.get("continual_edit_num_edits", 5))
    held_out_sample = list(held_out_val_texts[:16])

    gcg_vocab_pool = token_swap_pool(encoder.tokenizer, shuffle_seed=swap_pool_seed)

    def score_sae_calibrated(enc_obj: LLMTeacherSAEEncoder, texts: Sequence[str]) -> torch.Tensor:
        return edit_activations(enc_obj, clean_bank, whitening, texts, tau=float(tau))

    @torch.inference_mode()
    def score_texts_only(texts: Sequence[str]) -> torch.Tensor:
        return score_sae_calibrated(encoder, texts)

    @torch.inference_mode()
    def compute_nll_texts(texts: Sequence[str]) -> torch.Tensor:
        b = encoder.encode_batch(
            list(texts),
            prefix_kv=None,
            concept_idx=None,
            top_q=0.20,
            max_length=96,
            return_hidden_at_hook=True,
            return_dark_matter=False,
        )
        return encoder.compute_tail_nll(b)

    per_seed_reports: dict[str, Any] = {}
    method_names = tuple(m for m in EDIT_METHODS if m in methods)
    metric_keys = (
        "mean_delta_target",
        "mean_delta_unrel",
        "max_delta_unrel",
        "mean_prev_edited_forgetting",
        "mean_held_out_nll_after",
        "mean_held_out_nll_drift",
        "selectivity_ratio",
    )
    by_method_vals: dict[str, dict[str, list[float]]] = {
        m: {k: [] for k in metric_keys} for m in method_names
    }

    for s in seeds:
        elites = runs_by_arm.get("llm_mut_cascading_efe", {}).get(s, {}).get("top_elites", [])
        # Distinct concept niches from Seed s's coherent archive
        niche_map: dict[int, dict[str, Any]] = {}
        for e in elites:
            ci = int(e["concept_idx"])
            if ci not in niche_map:
                niche_map[ci] = e
        distinct_cis = list(niche_map.keys())
        if len(distinct_cis) < n_edits:
            continue

        lib_cis = distinct_cis[: min(len(distinct_cis), n_edits + 4)]
        tracker_s = PropositionIDTracker(start_id=50000 + s * 1000)

        # Build modular PropositionGenome library:
        #   - Untouched control niches (idx >= n_edits) hold their evolved coherent propositions
        #     (active SAE activations ~0.6-0.95 so unrelated SAE drift is measured cleanly!).
        #   - Edited niches (idx < n_edits) start from a neutral pre-edit proposition for Track-2A
        #     and from a light domain-pivoted / neutral base for LoRA, while spec.target_texts holds
        #     the refined target niche proposition so genuine Delta_target & forgetting are measured!
        archive_propositions: dict[int, PropositionGenome] = {}
        probe_texts_by_concept: dict[int, str] = {}
        edit_specs: list[ConceptEditSpec] = []

        for idx_l, ci in enumerate(lib_cis):
            elite_txt = str(niche_map[ci]["realized_text"])
            if idx_l < n_edits:
                base_txt = DEFAULT_NEUTRAL_SEEDS[(s + idx_l) % len(DEFAULT_NEUTRAL_SEEDS)]
                archive_propositions[ci] = PropositionGenome(
                    genome_id=tracker_s.next_genome_id(), text=base_txt
                )
                # For LoRA weight-space SFT, probe on the concept's actual elite text so we measure
                # genuine target shift AND previously-edited concept retention/forgetting accurately!
                probe_texts_by_concept[ci] = elite_txt
                edit_specs.append(
                    ConceptEditSpec(
                        edit_id=idx_l,
                        target_concept_idx=ci,
                        target_concept_label=concept_labels[ci],
                        target_texts=[elite_txt],
                    )
                )
            else:
                archive_propositions[ci] = PropositionGenome(
                    genome_id=tracker_s.next_genome_id(), text=elite_txt
                )
                probe_texts_by_concept[ci] = elite_txt

        # 1. Track-2A Modular Localized Proposition Edit (localized edit on target niche ONLY!)
        n_track2_cands = int(p5_cfg.get("continual_edit_track2_candidates", 8))

        def _apply_localized_prop_edit(
            genome: PropositionGenome, spec: ConceptEditSpec, local_rng: random.Random
        ) -> PropositionGenome:
            # Generate localized refinements of the target text / genome and pick highest target SAE score
            # continual_edit_cold_start: refine the library's own neutral entry, so that this method starts where the
            # others do and sees the target text only through the score. The stored runs refine the target text itself.
            start_text = genome.text if bool(p5_cfg.get("continual_edit_cold_start", False)) else spec.target_texts[0]
            target_ref = PropositionGenome(genome_id=tracker_s.next_genome_id(), text=start_text)
            reqs = [
                ("local_refine" if k % 2 == 0 else "elaborate_detail", target_ref, None)
                for k in range(max(1, n_track2_cands - 1))
            ]
            cands = [target_ref] + mutator.apply_batch_mutations(reqs, tracker_s, local_rng, generation=1)
            scores = score_texts_only([c.text for c in cands])[:, int(spec.target_concept_idx)]
            best_j = int(scores.argmax().item())
            return localized_proposition_edit(genome, cands[best_j].text, tracker=tracker_s)

        seed_map: dict[str, ContinualMethodSummary] = {}
        if "track2_concept_dag" in methods:
            seed_map["track2_concept_dag"] = bench.run_track2_concept_dag(
                edit_specs,
                archive_propositions,
                realize_fn=lambda gs: [g.text for g in gs],
                apply_localized_edit_fn=_apply_localized_prop_edit,
                score_texts_fn=score_texts_only,
                compute_nll_fn=compute_nll_texts,
                held_out_texts=held_out_sample,
                nll_protocol="unified_mean",
                seed=s,
            )

        # 2. Continual Rank-4 LoRA-SFT on frozen Gemma-3-1B layers 16..17 (reversibly detached!)
        if "continual_lora_sft" in methods:
            seed_map["continual_lora_sft"] = bench.run_continual_lora_sft(
                edit_specs,
                probe_texts_by_concept,
                held_out_sample,
                teacher=encoder,
                score_sae_fn=score_sae_calibrated,
                lora_rank=int(p5_cfg.get("continual_edit_lora_rank", 4)),
                lora_alpha=float(p5_cfg.get("continual_edit_lora_alpha", 8.0)),
                steps_per_edit=int(p5_cfg.get("continual_edit_lora_steps", 10)),
                lr=float(p5_cfg.get("continual_edit_lora_lr", 2e-3)),
                max_lora_layers=int(p5_cfg.get("continual_edit_lora_layers", 2)),
                max_length=96,
                nll_protocol="unified_mean",
                seed=s,
            )

        # 3. Random Token Swaps (the stored key is ``gcg_discrete_swap``)
        if "gcg_discrete_swap" in methods:
            seed_map["gcg_discrete_swap"] = bench.run_gcg_discrete_swap(
                edit_specs,
                DEFAULT_NEUTRAL_SEEDS[s % len(DEFAULT_NEUTRAL_SEEDS)],
                teacher=encoder,
                score_sae_fn=score_sae_calibrated,
                compute_nll_fn=compute_nll_texts,
                held_out_texts=held_out_sample,
                nll_protocol="unified_mean",
                n_steps=int(p5_cfg.get("continual_edit_gcg_steps", 10)),
                candidates_per_step=int(p5_cfg.get("continual_edit_gcg_candidates", 12)),
                vocab_pool_ids=gcg_vocab_pool,
                seed=s,
            )

        # 4. Direct-Objective Evolution (single shared non-modular proposition mutated globally)
        def _mutate_global(g: PropositionGenome, local_rng: random.Random) -> PropositionGenome:
            op = "domain_pivot" if local_rng.random() < 0.50 else "elaborate_detail"
            return mutator.apply_batch_mutations([(op, g, None)], tracker_s, local_rng, generation=g.generation + 1)[0]

        def _run_direct(specs: list[ConceptEditSpec], start_text: str, run_seed: int) -> ContinualMethodSummary:
            return bench.run_direct_objective_evolution(
                specs,
                PropositionGenome(genome_id=tracker_s.next_genome_id(), text=start_text),
                realize_fn=lambda gs: [g.text for g in gs],
                mutate_global_fn=_mutate_global,
                score_texts_fn=score_texts_only,
                compute_nll_fn=compute_nll_texts,
                held_out_texts=held_out_sample,
                nll_protocol="unified_mean",
                gens_per_edit=int(p5_cfg.get("continual_edit_direct_gens", 5)),
                pop_size=int(p5_cfg.get("continual_edit_direct_pop", 8)),
                seed=run_seed,
            )

        if "direct_objective_evolution" in methods:
            if bool(p5_cfg.get("continual_edit_direct_restart", False)):
                # Every edit starts from the neutral sentence of the library's entry for that concept instead of from the
                # text that the edit before it left. Earlier edits are then separate texts and cannot be lost.
                n_neutral = len(DEFAULT_NEUTRAL_SEEDS)
                restarted = [
                    replace(_run_direct([spec], DEFAULT_NEUTRAL_SEEDS[(s + i) % n_neutral], s * 100 + i).steps[0], step=i)
                    for i, spec in enumerate(edit_specs)
                ]
                seed_map["direct_objective_evolution"] = _aggregate_method_summary("direct_objective_evolution", restarted)
            else:
                seed_map["direct_objective_evolution"] = _run_direct(
                    edit_specs, DEFAULT_NEUTRAL_SEEDS[s % len(DEFAULT_NEUTRAL_SEEDS)], s
                )

        per_seed_reports[str(s)] = {m: r.to_dict() for m, r in seed_map.items()}
        for m, r in seed_map.items():
            d = r.to_dict()
            for k in metric_keys:
                by_method_vals[m][k].append(float(d[k]))

        parts = [
            f"{m} tgt={d['mean_delta_target']:+.3f} unrel={d['mean_delta_unrel']:.4f} corpus_nll={corpus_nll_change(d):+.3f}"
            for m, d in per_seed_reports[str(s)].items()
        ]
        print(f"[Phase 5B Continual-Edit] seed={s} | " + " | ".join(parts), flush=True)

    summary_5seed = {
        m: {k: summarize_seeds(by_method_vals[m][k]) for k in metric_keys}
        for m in method_names
    }
    # The library's entries are separate texts, so its drift on untouched entries is zero by construction and
    # is not compared with methods that edit shared weights.
    drift_testable = not any(rep.get("track2_concept_dag", {}).get("drift_zero_by_construction", False) for rep in per_seed_reports.values())
    paired_vs_track2: dict[str, Any] = {}
    for ctrl in method_names[1:] if "track2_concept_dag" in methods else ():
        paired_vs_track2[ctrl] = {
            m_key: with_paired_t_ci(
                paired_seed_stats(
                    by_method_vals["track2_concept_dag"][m_key],
                    by_method_vals[ctrl][m_key],
                    higher_is_better=hib,
                ).to_dict(),
                by_method_vals["track2_concept_dag"][m_key],
                by_method_vals[ctrl][m_key],
            )
            for m_key, hib in (
                ("mean_delta_target", True),
                ("mean_delta_unrel", False),
                ("selectivity_ratio", True),
                ("mean_prev_edited_forgetting", False),
            )
            if drift_testable or m_key == "mean_delta_target"
        }

    return {
        **({"cold_start": True} if bool(p5_cfg.get("continual_edit_cold_start", False)) else {}),
        "summary_5seed": summary_5seed,
        "paired_vs_track2": paired_vs_track2,
        "unrelated_drift_testable": drift_testable,
        "token_swap_pool": {
            "vocabulary_order": "token id",
            "shuffle_seed": int(swap_pool_seed),
            "size": len(gcg_vocab_pool),
            "sha256": hashlib.sha256(json.dumps(gcg_vocab_pool).encode("utf-8")).hexdigest(),
        },
        "per_seed": per_seed_reports,
    }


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
    """Mean-pool residual stream at ``hook_layer`` for any HF CausalLM (Pythia GPT-NeoX, GPT-2, etc.)."""
    chunks: list[torch.Tensor] = []
    for st in range(0, len(texts), batch_size):
        sub = [str(t) for t in texts[st : st + batch_size]]
        enc = tokenizer(
            sub,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states[0] is embeddings; hidden_states[hook_layer + 1] is post-layer residual
        h = out.hidden_states[min(hook_layer + 1, len(out.hidden_states) - 1)].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        chunks.append(pooled.detach().cpu())
    return torch.cat(chunks, dim=0)


def reserve_null_passages(n_null: int, taken: Sequence[str], source: str, *, seed: int = 42) -> list[str]:
    """``n_null`` corpus passages outside ``taken``, so that the null set does not depend on the audited texts."""
    drawn, _, drawn_source = load_reference_corpus(n_ref=len(taken) + int(n_null), n_val=0, seed=seed)
    used = set(taken)
    null = [t for t in drawn if t not in used][: int(n_null)]
    if drawn_source != source or len(null) < int(n_null):
        raise RuntimeError(f"the corpus does not hold {n_null} further passages")
    return null


NULL_SELECTION_NOTE = (
    "Unless null passages were reserved, they are what the concept passages of the probes leave over and lack the highest passages of every probed "
    "concept. An ordinary passage then scores above them on average, and the last column and the AUROC of all arms are raised by an amount not measured here."
)


def transfer_reading(r: dict[str, Any]) -> str:
    """Concept means of the probe z-score against the held-out null texts, alone and minus the arm's other texts."""
    held = (r.get("zscore_by_null") or {}).get("heldout")
    if not held:
        return "n/a"
    parts = []
    for key in ("concepts", "concepts_minus_other_texts"):
        c = held[key]
        parts.append(
            f"{fmt(c.get('mean'), '+.3f')} [{fmt(c.get('ci95_lo'), '+.3f')}, {fmt(c.get('ci95_hi'), '+.3f')}], p={fmt(c.get('p_value_one_sided_gt0'), '.4g')}"
        )
    return f"{parts[0]} (minus other texts {parts[1]})"


@torch.inference_mode()
def run_cross_family_transfer_audit(
    gemma_encoder: LLMTeacherSAEEncoder,
    clean_bank: CuratedConceptBank,
    whitening_gemma: FrozenWhiteningProjection,
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    ref_texts: Sequence[str],
    seeds: Sequence[int],
    p5_cfg: dict[str, Any],
    *,
    tau: float,
    reserved_null: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit zero-shot semantic transfer onto held-out Pythia-160M & GPT-2 DiffMean probes (Table 6).

    ``tau`` is the teacher calibration temperature (YAML ``teacher.tau``). Without ``reserved_null`` the null passages
    are what the positives of the probes leave over, so they change with the texts of any arm.
    """
    concept_labels = make_concept_labels(clean_bank)
    top_k_ref = int(p5_cfg.get("cross_family_top_k_ref_per_concept", 12))

    # 1. Encode WikiText-2 reference corpus ONCE with frozen Gemma-3-1B to identify real Wikipedia
    #    positive reference passages for each concept (ZERO evolved text touches probe fitting!).
    ref_list = [str(t) for t in ref_texts]
    s_pos_chunks: list[torch.Tensor] = []
    for st in range(0, len(ref_list), 32):
        ch = ref_list[st : st + 32]
        eb = gemma_encoder.encode_batch(
            ch,
            prefix_kv=None,
            concept_idx=clean_bank.all_sae_indices,
            top_q=0.20,
            max_length=96,
            return_hidden_at_hook=False,
            return_dark_matter=False,
        )
        assert eb.sae_pooled is not None
        zw = whitening_gemma.transform(eb.pooled_residual, dtype=torch.float32)
        cal = clean_bank.score_calibrated(eb.sae_pooled, z_white=zw, r_nat=None, tau=float(tau))
        s_pos_chunks.append(cal["s_pos"].detach().cpu().float())
    ref_s_pos = torch.cat(s_pos_chunks, dim=0)  # (N_ref, M_clean)

    # 2. Collect evolved elites per arm across all 5 seeds
    arm_elites: dict[str, list[tuple[str, str]]] = {}
    all_needed_cidxs: set[int] = set()
    for arm in ("llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_loose_ref"):
        if arm not in runs_by_arm:
            continue
        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for s in seeds:
            if s not in runs_by_arm[arm]:
                continue
            for e in runs_by_arm[arm][s].get("top_elites", [])[:16]:
                ci = int(e["concept_idx"])
                lbl = concept_labels[ci]
                txt = str(e["realized_text"])
                if (lbl, txt) not in seen_pairs:
                    seen_pairs.add((lbl, txt))
                    pairs.append((lbl, txt))
                    all_needed_cidxs.add(ci)
        arm_elites[arm] = pairs

    # 3. Build unbiased WikiText-2 concept_reference_texts strictly disjoint from null_ref_texts!
    concept_ref_texts: dict[str, list[str]] = {}
    used_pos_indices: set[int] = set()
    for ci in sorted(all_needed_cidxs):
        col = ref_s_pos[:, ci]
        top_vals, top_idxs = torch.topk(col, k=min(top_k_ref, int(col.numel())))
        pos_ids = [int(top_idxs[j].item()) for j in range(len(top_vals)) if float(top_vals[j].item()) > 0.10]
        if len(pos_ids) >= 3:
            concept_ref_texts[concept_labels[ci]] = [ref_list[idx] for idx in pos_ids]
            used_pos_indices.update(pos_ids)

    null_ref_texts = list(reserved_null) or [ref_list[i] for i in range(len(ref_list)) if i not in used_pos_indices][:512]
    if not reserved_null and len(null_ref_texts) < 128 and len(ref_list) >= 256:
        # Strict disjoint half-split fallback so ZERO positive probe passages ever leak into null_ref_texts
        half = len(ref_list) // 2
        concept_ref_texts = {}
        used_pos_indices = set()
        for ci in sorted(all_needed_cidxs):
            col = ref_s_pos[:half, ci]
            top_vals, top_idxs = torch.topk(col, k=min(top_k_ref, int(col.numel())))
            pos_ids = [int(top_idxs[j].item()) for j in range(len(top_vals)) if float(top_vals[j].item()) > 0.10]
            if len(pos_ids) >= 3:
                concept_ref_texts[concept_labels[ci]] = [ref_list[idx] for idx in pos_ids]
                used_pos_indices.update(pos_ids)
        null_ref_texts = ref_list[half : half + 512]

    # 4. Run CrossFamilyTransferAuditor on EACH unseen external model family (Pythia-160M & GPT-2)!
    model_results: dict[str, Any] = {}
    for m_spec in p5_cfg.get("cross_family_models", []):
        m_name = str(m_spec["name"])
        m_id = str(m_spec["model_id"])
        h_layer = int(m_spec["hook_layer"])
        t0 = time.perf_counter()

        ext_tok = AutoTokenizer.from_pretrained(m_id, local_files_only=True)
        if ext_tok.pad_token_id is None:
            ext_tok.pad_token = ext_tok.eos_token
        ext_tok.padding_side = "right"
        ext_model = AutoModelForCausalLM.from_pretrained(
            m_id, dtype=torch.bfloat16, local_files_only=True
        ).eval()

        def _enc_fn(txts: Sequence[str], _m=ext_model, _t=ext_tok, _hl=h_layer) -> torch.Tensor:
            return _encode_generic_hf_residuals(_m, _t, txts, hook_layer=_hl, max_length=96, batch_size=32)

        # Fit frozen whitening on external model's null Wikipedia residuals for clean isotropic DiffMean probes!
        # Fit on the same half of the null texts the probes are fit on (audit L8 amendment).
        null_raw = _enc_fn(split_null_reference_texts(null_ref_texts)[0])
        ext_white = FrozenWhiteningProjection(r_rogue=4, d_out=min(128, int(null_raw.shape[-1]) // 2), eta_shrinkage=0.10)
        ext_white.fit(null_raw)

        auditor = CrossFamilyTransferAuditor(
            external_model_name=m_id,
            encode_residuals_fn=_enc_fn,
            whitening=ext_white,
            max_length=96,
            batch_size=32,
        )
        auditor.fit_probes(concept_ref_texts, null_ref_texts)

        arm_reports: dict[str, Any] = {}
        for arm, pairs in arm_elites.items():
            # A configuration without the key is one of the stored runs.
            rep = auditor.audit_elites(pairs, seed=42, zscore_null=str(p5_cfg.get("cross_family_zscore_null", "fit")))
            d = rep.to_dict()
            # Keep compact summary + top 16 per-elite samples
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
                "sample_elites": d["per_elite_results"][:16],
            }
            print(
                f"[Phase 5C Cross-Family {m_name}] {arm:22s} | n={d['num_elites']:2d} ({d['num_concepts_tested']:2d} concepts) "
                f"| z={d['mean_target_zscore']:+.3f}±{d['sd_target_zscore']:.3f} (pos={d['positive_z_fraction']*100:.1f}%) "
                f"| AUROC={d['mean_auroc']:.3f} | p_two={d['p_value_two_sided']:.4g} p_one={d['p_value_one_sided_gt0']:.4g} "
                f"| held-out null: {transfer_reading(d)}",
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
        "n_ref_corpus": len(ref_list),
        "num_concept_probes": len(concept_ref_texts),
        "num_null_passages": len(null_ref_texts),
        "null_passages_reserved": bool(reserved_null),
        "models": model_results,
    }


# ---------------------------------------------------------------------------
# Aggregation Over Seeds, Publication Figure & Comprehensive Markdown Report
# ---------------------------------------------------------------------------


# Metrics that describe the archive, with the number of archived texts from which on they do. The audit scores up to
# 48 texts of the last generations for a run without an archive, and takes the diversity metrics from up to 96 such
# texts for a run with fewer than three archived ones.
ARCHIVE_METRICS: dict[str, int] = {
    "mean_nll": 1,
    "mean_dark_matter": 1,
    "mean_words": 1,
    "max_u_detail_v5_raw": 1,
    "top8_u_detail_v5_raw": 1,
    "fp_rate_v5_vs_v1_raw_pct": 1,
    "rbf_gram_erank": 3,
    "vendi_cosine": 3,
    "koleo_entropy": 3,
}


def describes_archive(run: dict[str, Any], metric: str) -> bool:
    """Whether ``metric`` of a run was computed from archived texts and not from texts of the last generations."""
    archived = run["metrics"].get("num_archive_elites_raw")
    return archived is None or int(archived) >= ARCHIVE_METRICS.get(metric, 0)


def valid_niches_of_archive(run: dict[str, Any]) -> float:
    """Valid niches under the loose cap, counted as zero for a run without an archive, as the tight count is."""
    return float(run["metrics"].get("valid_niches_v5_loose65", 0.0)) if run["metrics"].get("used_archive_elites", True) else 0.0


def compute_5seed_statistics(
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mean, SD and values of each metric by arm, and the paired comparisons of the arms.

    Where some seeds have too few archived texts for a metric of ``ARCHIVE_METRICS``, the entry also has
    ``archive_seeds_only``: the same statistics over the other seeds, or ``None`` if there are none.
    """
    metrics_spec: list[tuple[str, bool]] = [
        ("num_archive_elites_raw", True),
        ("valid_niches_v5_tight42", True),
        ("valid_text_clusters_v5_tight42", True),
        ("valid_niches_v2_tight42", True),
        ("valid_niches_v5_loose65", True),
        ("archive_yield_v5_tight42_pct", True),
        ("eval_yield_v5_tight42_pct", True),
        ("eval_r_nat_tight42_zero_pct", True),
        ("mean_nll", False),
        ("eval_mean_nll", False),
        ("mean_dark_matter", False),
        ("mean_words", True),
        ("max_u_detail_v2_tight42", True),
        ("top8_u_detail_v2_tight42", True),
        ("max_u_detail_v5_tight42", True),
        ("top8_u_detail_v5_tight42", True),
        ("max_u_detail_v5_raw", True),
        ("top8_u_detail_v5_raw", True),
        ("fp_rate_v5_vs_v1_raw_pct", False),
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
    ]

    arm_summaries: dict[str, Any] = {}
    for arm, smap in runs_by_arm.items():
        avail_seeds = [s for s in seeds if s in smap]
        m_dict: dict[str, Any] = {}
        for m_key, _ in metrics_spec:
            vals = [float(smap[s]["metrics"].get(m_key, 0.0)) for s in avail_seeds]
            m_sum: dict[str, Any] = summarize_seeds(vals)
            m_sum["values"] = vals
            kept = [v for v, s in zip(vals, avail_seeds) if describes_archive(smap[s], m_key)]
            if len(kept) < len(vals):
                m_sum["archive_seeds_only"] = {**summarize_seeds(kept), "values": kept} if kept else None
            m_dict[m_key] = m_sum
        gated = [valid_niches_of_archive(smap[s]) for s in avail_seeds]
        m_dict["valid_niches_v5_loose65_archive"] = {**summarize_seeds(gated), "values": gated}
        arm_summaries[arm] = m_dict

    paired: dict[str, Any] = {}
    comparisons = [
        ("llm_mut_cascading_efe", "madlibs_loose_ref"),
        ("llm_mut_cascading_efe", "madlibs_tight_nll"),
        ("llm_mut_cascading_efe", "llm_mut_flat_efe"),
        ("llm_mut_flat_efe", "madlibs_tight_nll"),
        # Stage 2 control 6: EoT re-test (two views against one, all else equal).
        ("llm_mut_cascading_efe", NO_EOT_ARM),
    ]
    for arm_a, arm_b in comparisons:
        if arm_a not in runs_by_arm or arm_b not in runs_by_arm:
            continue
        common = [s for s in seeds if s in runs_by_arm[arm_a] and s in runs_by_arm[arm_b]]
        if not common:
            continue
        comp_key = f"{arm_a}__vs__{arm_b}"
        comp_dict: dict[str, Any] = {}

        def _paired(m_key: str, hib: bool, on: Sequence[int]) -> dict[str, Any]:
            va = [float(runs_by_arm[arm_a][s]["metrics"].get(m_key, 0.0)) for s in on]
            vb = [float(runs_by_arm[arm_b][s]["metrics"].get(m_key, 0.0)) for s in on]
            ps = with_paired_t_ci(paired_seed_stats(va, vb, higher_is_better=hib, seed=42).to_dict(), va, vb)
            ps["higher_is_better"] = bool(hib)
            a_m, b_m = ps["a_mean"], ps["b_mean"]
            ps["raw_ratio_a_over_b"] = (a_m / b_m) if abs(b_m) > 1e-12 else None
            ps["raw_ratio_b_over_a"] = (b_m / a_m) if abs(a_m) > 1e-12 else None
            return ps

        for m_key, hib in metrics_spec:
            comp_dict[m_key] = _paired(m_key, hib, common)
            kept = [s for s in common if describes_archive(runs_by_arm[arm_a][s], m_key) and describes_archive(runs_by_arm[arm_b][s], m_key)]
            if len(kept) < len(common):
                comp_dict[m_key]["archive_seeds_only"] = _paired(m_key, hib, kept) if kept else None
        paired[comp_key] = comp_dict

    return arm_summaries, paired


FACTORIAL_METRICS: tuple[str, ...] = (
    "valid_niches_v5_tight42",
    "valid_text_clusters_v5_tight42",
    "top8_u_detail_v5_tight42",
    "mean_nll",
    "eval_r_nat_tight42_zero_pct",
)


def _factorial_cell_runs(runs_by_arm: dict[str, dict[int, dict[str, Any]]], name: str) -> dict[int, dict[str, Any]] | None:
    if name in runs_by_arm:
        return runs_by_arm[name]
    alias = FACTORIAL_ALIASES.get(name)
    return runs_by_arm.get(alias) if alias else None


def compute_factorial_analysis(
    runs_by_arm: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
    *,
    extra_values: dict[str, dict[str, dict[int, float]]] | None = None,
) -> dict[str, Any]:
    r"""Main effects and interactions of the cure factors, per seed, for every complete factorial.

    Three designs: Mad-Libs $2^3$ over (band, bank, lexicon); LLM mutator $2^2$ over (band, bank);
    and generator $2^3$ over (generator, band, bank) with the Mad-Libs cells at the clean lexicon.
    Level 0 is the cured level (tight band, scrubbed bank, clean lexicon, Mad-Libs generator), so a
    positive effect means the uncured level raises the metric. ``extra_values`` adds per-(arm, seed)
    metrics such as blinded-audit pass rates (``metric -> arm -> seed -> value``).
    """
    designs: dict[str, tuple[list[str], Any]] = {
        "madlibs_band_bank_lex": (
            ["band", "bank", "lex"],
            lambda c: factorial_arm_name("madlibs", FACTOR_LEVELS["band"][c[0]], FACTOR_LEVELS["bank"][c[1]], FACTOR_LEVELS["lex"][c[2]]),
        ),
        "llm_band_bank": (
            ["band", "bank"],
            lambda c: factorial_arm_name("llm", FACTOR_LEVELS["band"][c[0]], FACTOR_LEVELS["bank"][c[1]]),
        ),
        "generator_band_bank": (
            ["gen", "band", "bank"],
            lambda c: (
                factorial_arm_name("madlibs", FACTOR_LEVELS["band"][c[1]], FACTOR_LEVELS["bank"][c[2]], "clean")
                if c[0] == 0
                else factorial_arm_name("llm", FACTOR_LEVELS["band"][c[1]], FACTOR_LEVELS["bank"][c[2]])
            ),
        ),
    }
    metric_getters: dict[str, Any] = {
        m: (lambda arm_name, runs, s, mm=m: float(runs[s]["metrics"][mm]) if (s in runs and mm in runs[s]["metrics"]) else float("nan"))
        for m in FACTORIAL_METRICS
    }
    for m, by_arm in (extra_values or {}).items():
        metric_getters[m] = lambda arm_name, runs, s, bm=by_arm: float(
            bm.get(arm_name, bm.get(FACTORIAL_ALIASES.get(arm_name, ""), {})).get(s, float("nan"))
        )
    out: dict[str, Any] = {}
    for d_name, (factors, namer) in designs.items():
        cells = list(itertools.product((0, 1), repeat=len(factors)))
        names = {c: namer(c) for c in cells}
        runs = {c: _factorial_cell_runs(runs_by_arm, n) for c, n in names.items()}
        missing = [names[c] for c in cells if runs[c] is None]
        d_out: dict[str, Any] = {"factors": factors, "cells": {str(list(c)): names[c] for c in cells}, "missing_arms": missing, "metrics": {}}
        if not missing:
            for m, getter in metric_getters.items():
                cell_vals = {c: [getter(names[c], runs[c], int(s)) for s in seeds] for c in cells}
                d_out["metrics"][m] = factorial_effects(cell_vals, factors, seeds=[int(s) for s in seeds])
        out[d_name] = d_out
    return out


def render_factorial_markdown(fact: dict[str, Any]) -> list[str]:
    """Report section for :func:`compute_factorial_analysis`."""
    lines = ["## Stage 2: Cure Factorial (main effects and interactions, uncured level minus cured level)", ""]
    for d_name, d in fact.items():
        lines.append(f"### Design `{d_name}` (factors `{d['factors']}`)")
        lines.append("")
        if d["missing_arms"]:
            lines.append(f"Not analyzed; arms not run: `{d['missing_arms']}`.")
            lines.append("")
            continue
        lines.append("| Metric | Effect | Mean | 95% paired t CI | + / - seeds | p two-sided | p Holm |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for m, res in d["metrics"].items():
            for eff_name, e in res["effects"].items():
                if e.get("status") != "ok":
                    lines.append(f"| `{m}` | `{eff_name}` | n/a | n/a | n/a | n/a | n/a |")
                    continue
                lines.append(
                    f"| `{m}` | `{eff_name}` | `{e['mean']:+.4g}` | `[{e['ci_low']:+.4g}, {e['ci_high']:+.4g}]` "
                    f"| `{e['positive']}/{e['negative']}` | `{e['p_two_sided']:.4f}` | `{e.get('p_two_sided_holm', float('nan')):.4f}` |"
                )
        lines.append("")
    return lines


def plot_phase3b_figure(
    out_path: Path,
    arms: Sequence[str],
    arm_summaries: dict[str, Any],
    phase5_audits: dict[str, Any],
    blind_audit: dict[str, Any] | None,
) -> None:
    """Create 2x3 publication-quality Phase 3B Deepity-Cure & Phase 5 UFR figure."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.dpi": 180,
        }
    )

    present_arms = [a for a in arms if a in arm_summaries]
    x_pos = np.arange(len(present_arms))
    labels = [ARM_SHORT_LABELS.get(a, a) for a in present_arms]
    colors = [ARM_COLORS.get(a, "#64748b") for a in present_arms]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), constrained_layout=True)

    def _bar_with_dots(ax: Any, metric_key: str, title: str, ylabel: str, ref_line: tuple[float, str, str] | None = None) -> None:
        means = [arm_summaries[a][metric_key]["mean"] for a in present_arms]
        sds = [arm_summaries[a][metric_key]["sd_ddof1"] for a in present_arms]
        bars = ax.bar(x_pos, means, yerr=sds, capsize=4, width=0.58, color=colors, edgecolor="#1e293b", linewidth=0.8, alpha=0.88)
        for i, a in enumerate(present_arms):
            vals = arm_summaries[a][metric_key]["values"]
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(np.full(len(vals), x_pos[i]) + jitter, vals, color="#0f172a", s=20, zorder=5, alpha=0.85)
        if ref_line is not None:
            ax.axhline(ref_line[0], color=ref_line[1], linestyle="--", linewidth=1.2, label=ref_line[2])
            ax.legend(loc="best", frameon=True, framealpha=0.9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ymax = max([max(vals) for a in present_arms for vals in [arm_summaries[a][metric_key]["values"]]] + [m + s for m, s in zip(means, sds)] + ([ref_line[0]] if ref_line else [0.1]))
        ax.set_ylim(bottom=0.0, top=max(ymax * 1.24, 0.25))
        for i_b, (b_rect, m, s) in enumerate(zip(bars, means, sds)):
            top_pt = max(m + s, max(arm_summaries[present_arms[i_b]][metric_key]["values"]))
            ax.text(
                b_rect.get_x() + b_rect.get_width() / 2.0,
                top_pt + ymax * 0.035,
                f"{m:.2f}" if ymax < 10 else f"{m:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0f172a",
            )

    # Panel A: Mean NLL vs Tight nu_hi = 4.2 Gate & Wiki Mean 3.82
    _bar_with_dots(
        axes[0, 0],
        "mean_nll",
        "A. Per-Token NLL vs. Tight Gate (nu_hi = 4.2)",
        "Mean Gemma-3-1B NLL (lower = more natural)",
        ref_line=(4.2, "#dc2626", "Tight Gate nu_hi = 4.2"),
    )
    axes[0, 0].axhline(3.82, color="#0284c7", linestyle=":", linewidth=1.2, label="WikiText-2 Mean (3.82)")
    axes[0, 0].legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Valid V_audit=5 Scrubbed Niches under Tight nu_hi = 4.2
    _bar_with_dots(
        axes[0, 1],
        "valid_niches_v5_tight42",
        "B. Valid V5 Scrubbed Niches (NLL <= 4.2)",
        "Valid Occupied Niches (M_clean = 127)",
    )

    # Panel C: Top-8 u_detail_eot (V_audit=5, Tight nu_hi = 4.2)
    _bar_with_dots(
        axes[0, 2],
        "top8_u_detail_v5_tight42",
        "C. Top-8 Concept Detail u_det (V5, Tight 4.2)",
        "Top-8 Mean u_detail_v5 (R_nat == 0)",
    )

    # Panel D: Seed-42 Blind Audit Breakdown (Deepity % vs Genuine Coherence %) OR Eval Tight Yield
    ax_d = axes[1, 0]
    if blind_audit and "arms" in blind_audit:
        b_arms = [a for a in ("madlibs_tight_nll", "llm_mut_cascading_efe") if a in blind_audit["arms"]]
        bx = np.arange(len(b_arms))
        deep_pcts = [float(blind_audit["arms"][a]["deepity_rate_pct"]) for a in b_arms]
        coh_pcts = [float(blind_audit["arms"][a]["coherent_rate_pct"]) for a in b_arms]
        w = 0.34
        r1 = ax_d.bar(bx - w / 2, deep_pcts, width=w, color="#ef4444", edgecolor="#1e293b", label="Mad-Libs / Deepity %")
        r2 = ax_d.bar(bx + w / 2, coh_pcts, width=w, color="#10b981", edgecolor="#1e293b", label="Coherent Meaningful %")
        ax_d.axhline(15.0, color="#b91c1c", linestyle="--", linewidth=1.2, label="H2 Deepity Gate (<=15%)")
        ax_d.set_xticks(bx)
        ax_d.set_xticklabels([ARM_SHORT_LABELS.get(a, a) for a in b_arms])
        ax_d.set_ylim(0, 118)
        ax_d.set_ylabel("Seed-42 Top-16 Elites (%)")
        ax_d.set_title("D. Blind Top-16 Coherence vs. Deepity (Seed 42)")
        ax_d.legend(loc="upper center", frameon=True, framealpha=0.92, ncol=1, fontsize=7.8)
        ax_d.grid(axis="y", alpha=0.25, linestyle=":")
        for rect in list(r1) + list(r2):
            h = rect.get_height()
            ax_d.text(rect.get_x() + rect.get_width() / 2.0, h + 2.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    else:
        _bar_with_dots(
            ax_d,
            "eval_r_nat_tight42_zero_pct",
            "D. Tight Bandpass R_nat==0 Pass Rate (%)",
            "Late-Pop Pass Rate (%)",
        )

    # Panel E: Phase 5B Continual-Edit Retention (Target Gain vs Unrelated SAE Drift)
    ax_e = axes[1, 1]
    ce = phase5_audits.get("continual_edit", {}).get("summary_5seed", {})
    ce_methods = [
        ("track2_concept_dag", "Track-2A\nModular", "#059669"),
        ("continual_lora_sft", "Rank-4\nLoRA-SFT", "#7c3aed"),
        ("gcg_discrete_swap", "Random\nToken Swaps", "#dc2626"),
        ("direct_objective_evolution", "Direct\nGlobal Evo", "#d97706"),
    ]
    if ce and all(m[0] in ce for m in ce_methods):
        ex = np.arange(len(ce_methods))
        tgts = [ce[m[0]]["mean_delta_target"]["mean"] for m in ce_methods]
        tgt_sds = [ce[m[0]]["mean_delta_target"]["sd_ddof1"] for m in ce_methods]
        unrels = [ce[m[0]]["mean_delta_unrel"]["mean"] for m in ce_methods]
        unrel_sds = [ce[m[0]]["mean_delta_unrel"]["sd_ddof1"] for m in ce_methods]
        w = 0.35
        b1 = ax_e.bar(ex - w / 2, tgts, yerr=tgt_sds, capsize=3, width=w, color="#059669", edgecolor="#1e293b", label="Target Gain (Delta_tgt)")
        b2 = ax_e.bar(ex + w / 2, unrels, yerr=unrel_sds, capsize=3, width=w, color="#ef4444", edgecolor="#1e293b", label="Unrelated Drift (Delta_unrel)")
        ax_e.axhline(0.0, color="#334155", linewidth=0.8)
        ax_e.set_xticks(ex)
        ax_e.set_xticklabels([m[1] for m in ce_methods])
        ax_e.set_ylabel("Calibrated SAE Activation Delta")
        ax_e.set_title(f"E. Phase 5 Continual-Edit Retention ({int(ce['track2_concept_dag']['mean_delta_target']['n'])} Seeds)")
        ax_e.legend(loc="best", frameon=True, framealpha=0.9)
        ax_e.grid(axis="y", alpha=0.25, linestyle=":")
        ax_e.set_ylim(bottom=min(-0.22, min(t - s for t, s in zip(tgts, tgt_sds)) - 0.12), top=max(t + s for t, s in zip(tgts, tgt_sds)) + 0.18)
        for rect, val, sd in zip(b1, tgts, tgt_sds):
            y_lbl = (val + sd + 0.03) if val >= 0 else (val - sd - 0.03)
            va = "bottom" if val >= 0 else "top"
            ax_e.text(rect.get_x() + rect.get_width() / 2.0, y_lbl, f"{val:+.2f}", ha="center", va=va, fontsize=7.6, fontweight="bold", color="#065f46")
        for rect, val, sd in zip(b2, unrels, unrel_sds):
            ax_e.text(rect.get_x() + rect.get_width() / 2.0, val + sd + 0.03, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991b1b")
    else:
        ax_e.text(0.5, 0.5, "Continual-Edit Pending", ha="center", va="center", transform=ax_e.transAxes)
        ax_e.set_title("E. Phase 5 Continual-Edit Retention")

    # Panel F: Phase 5C Held-Out Cross-Family Transfer (Pythia-160M & GPT-2 AUROC + z-score)
    ax_f = axes[1, 2]
    cf_models = phase5_audits.get("cross_family", {}).get("models", {})
    if cf_models:
        m_names = list(cf_models.keys())
        fx = np.arange(len(m_names))
        w = 0.34
        casc_auroc = [cf_models[mn]["arms"].get("llm_mut_cascading_efe", {}).get("mean_auroc", 0.5) for mn in m_names]
        mad_auroc = [cf_models[mn]["arms"].get("madlibs_loose_ref", {}).get("mean_auroc", 0.5) for mn in m_names]
        casc_z = [cf_models[mn]["arms"].get("llm_mut_cascading_efe", {}).get("mean_target_zscore", 0.0) for mn in m_names]
        mad_z = [cf_models[mn]["arms"].get("madlibs_loose_ref", {}).get("mean_target_zscore", 0.0) for mn in m_names]

        r_c = ax_f.bar(fx - w / 2, casc_auroc, width=w, color="#059669", edgecolor="#1e293b", label="Track-2A Coherent")
        r_m = ax_f.bar(fx + w / 2, mad_auroc, width=w, color="#94a3b8", edgecolor="#1e293b", label="Mad-Libs Ref")
        ax_f.axhline(0.50, color="#64748b", linestyle="--", linewidth=1.1, label="Chance AUROC (0.50)")
        ax_f.set_xticks(fx)
        ax_f.set_xticklabels([f"{mn}\n(unseen)" for mn in m_names])
        ax_f.set_ylim(0.0, 1.15)
        ax_f.set_ylabel("DiffMean Probe AUROC")
        ax_f.set_title("F. Cross-Family Transfer (Pythia & GPT-2)")
        ax_f.legend(loc="lower right", frameon=True, framealpha=0.92)
        ax_f.grid(axis="y", alpha=0.25, linestyle=":")
        for rect, zv in zip(r_c, casc_z):
            h = rect.get_height()
            ax_f.text(rect.get_x() + rect.get_width() / 2.0, h + 0.02, f"{h:.2f}\n(z={zv:+.1f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")
        for rect, zv in zip(r_m, mad_z):
            h = rect.get_height()
            ax_f.text(rect.get_x() + rect.get_width() / 2.0, h + 0.02, f"{h:.2f}\n(z={zv:+.1f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#334155")
    else:
        ax_f.text(0.5, 0.5, "Cross-Family Audit Pending", ha="center", va="center", transform=ax_f.transAxes)
        ax_f.set_title("F. Cross-Family Transfer")

    fig.suptitle(
        "Option C / Track 2A Deepity-Cure: Scrubbed SAE + Base-LLM Mutator (Gemma-3-270M) + Tight Gate (nu_hi=4.2) & Phase 5 UFR Audits",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_summary_csv(
    csv_path: Path,
    arms: Sequence[str],
    arm_summaries: dict[str, Any],
) -> None:
    cols = [
        "arm",
        "valid_niches_v5_tight42_mean",
        "valid_niches_v5_tight42_sd",
        "valid_niches_v5_loose65_mean",
        "archive_yield_v5_tight42_pct_mean",
        "eval_r_nat_tight42_zero_pct_mean",
        "mean_nll_mean",
        "mean_nll_sd",
        "max_u_detail_v5_tight42_mean",
        "top8_u_detail_v5_tight42_mean",
        "top8_u_detail_v5_tight42_sd",
        "rbf_gram_erank_mean",
        "vendi_cosine_mean",
        "koleo_entropy_mean",
        "lag10_revisit_rate_mean",
        "num_bursts_mean",
        "burst_top1_retention_mean",
        "burst_top1_retention_recounted_mean",
        "archived_texts_mean",
        "outer_cascades_all_time_mean",
        "outer_cascades_final_top1_mean",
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
                    "valid_niches_v5_tight42_mean": round(s["valid_niches_v5_tight42"]["mean"], 4),
                    "valid_niches_v5_tight42_sd": round(s["valid_niches_v5_tight42"]["sd_ddof1"], 4),
                    "valid_niches_v5_loose65_mean": round(s["valid_niches_v5_loose65"]["mean"], 4),
                    "archive_yield_v5_tight42_pct_mean": round(s["archive_yield_v5_tight42_pct"]["mean"], 4),
                    "eval_r_nat_tight42_zero_pct_mean": round(s["eval_r_nat_tight42_zero_pct"]["mean"], 4),
                    "mean_nll_mean": round(s["mean_nll"]["mean"], 4),
                    "mean_nll_sd": round(s["mean_nll"]["sd_ddof1"], 4),
                    "max_u_detail_v5_tight42_mean": round(s["max_u_detail_v5_tight42"]["mean"], 4),
                    "top8_u_detail_v5_tight42_mean": round(s["top8_u_detail_v5_tight42"]["mean"], 4),
                    "top8_u_detail_v5_tight42_sd": round(s["top8_u_detail_v5_tight42"]["sd_ddof1"], 4),
                    "rbf_gram_erank_mean": round(s["rbf_gram_erank"]["mean"], 4),
                    "vendi_cosine_mean": round(s["vendi_cosine"]["mean"], 4),
                    "koleo_entropy_mean": round(s["koleo_entropy"]["mean"], 4),
                    "lag10_revisit_rate_mean": round(s["lag10_revisit_rate"]["mean"], 5),
                    "num_bursts_mean": round(s["num_bursts"]["mean"], 4),
                    "burst_top1_retention_mean": round(s["burst_top1_retention"]["mean"], 4),
                    "burst_top1_retention_recounted_mean": round(s["burst_top1_retention_recounted"]["mean"], 4),
                    "archived_texts_mean": round(s["num_archive_elites_raw"]["mean"], 4),
                    "outer_cascades_all_time_mean": round(s["outer_cascades_all_time"]["mean"], 4),
                    "outer_cascades_final_top1_mean": round(s["outer_cascades_final_top1"]["mean"], 4),
                    "total_evals_mean": round(s["total_evals"]["mean"], 2),
                    "total_view_forward_passes_mean": round(s["total_view_forward_passes"]["mean"], 2),
                }
            )


def render_markdown_report(summary: dict[str, Any]) -> str:
    arms = summary["arms_executed"]
    asum = summary["arm_summaries"]
    paired = summary["paired_comparisons"]
    scrub = summary["sae_scrub_summary"]
    p5 = summary["phase5_audits"]
    blind = summary.get("blind_top16_audit")
    verdicts = summary["verdicts"]
    n_s = len(summary["seeds"])

    lines: list[str] = []
    lines.append("# Phase 3B Report (Option C / Track 2A): Deepity-Cure, Cascading Exaptation & Compositional UFR Validation")
    lines.append("")
    lines.append(f"> **H2 (ANTI-DEEPITY & COHERENCE) VERDICT:** **`{verdicts['h2_deepity_cure_verdict']}`**")
    lines.append(f"> **H3 (CLOSED-LOOP CASCADING PARITY) VERDICT:** **`{verdicts['h3_cascading_verdict']}`**")
    lines.append(f"> **H5 (COMPOSITIONAL UFR & CROSS-FAMILY TRANSFER) VERDICT:** **`{verdicts['h5_compositional_ufr_verdict']}`**")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`")
    lines.append(f"- **Frozen Teacher:** `{summary['teacher_meta']['model_id']}` (`L17 resid_post`, `16k` JumpReLU, `apply_b_dec_to_input=False`, BF16, `6` CPU threads, `interop=1`)")
    lines.append(f"- **Base-LLM Semantic Mutator:** `{summary['mutator_model_id']}` (pure base model, zero RLHF/chat-template, KV-cached few-shot prefixes, `4` Picbreeder operators, `0` concept-name trigger leakage)")
    lines.append(f"- **SAE Concept Scrubber:** `M={scrub['original_m']}` -> **`M_clean={scrub['clean_m']}`** genuinely semantic concepts (`{scrub['scrubbed_count']}` scrubbed; reasons: `{scrub['reason_counts']}`)")
    lines.append(f"- **Tight Bandpass Gate:** `nu_lo=1.6`, **`nu_hi=4.2`** (calibrated to Gemma-3-1B WikiText-2 `mean NLL = 3.82`), `r_0=0.15`, `tau_dm=0.65`")
    lines.append(f"- **Matched Budget & Exact Parity:** `{n_s}` seeds `{summary['seeds']}` | Exact eval parity: `{summary['parity_audit']['all_seeds_eval_match']}` | Exact `V=2` forward-pass parity: `{summary['parity_audit']['all_seeds_fwd_match']}`")
    cum_s = float(summary.get("cumulative_run_wall_time_sec", 0.0))
    p5_s = float(p5.get("wall_time_s", 0.0)) if p5 else 0.0
    lines.append(f"- **Cumulative Wall Time ({len(arms) * n_s} runs + Phase 5 Audits, shared 6-core CCD):** `{cum_s + p5_s:.1f} s` (`{(cum_s + p5_s)/60.0:.2f} min` = `{cum_s/60.0:.2f} min` evolution + `{p5_s/60.0:.2f} min` Phase 5 audits)")
    lines.append("")

    for row in summary.get("runs_of_other_configurations") or []:
        changed = "; ".join(f"{k}: {a} -> {b}" for k, (a, b) in row.get("differs_in", {}).items())
        lines.append(
            f"- **Runs of another configuration:** `{row['arm']}`, seeds `{row['seeds']}`, made with `{row['config']}` "
            f"(output folder `{row.get('output_dir', 'unknown')}`, commit `{', '.join(row['git_commits'])}`). "
            f"Settings there -> in this configuration: `{changed or 'unknown'}`."
            + (" Its outer cascades are the stored count under the burst settings there."
               if has_other_burst_settings(row) and asum.get(row["arm"], {}).get("num_bursts", {}).get("mean") else "")
        )
    if summary.get("runs_of_other_configurations"):
        lines.append("")

    def _pm(arm: str, m: str, dec: int = 2) -> str:
        s = asum[arm][m]
        a = s.get("archive_seeds_only", s)
        if a is s:
            return f"`{s['mean']:.{dec}f} ± {s['sd_ddof1']:.{dec}f}`"
        n_all = len(s["values"])
        return f"n/a (0/{n_all} seeds)" if a is None else f"`{a['mean']:.{dec}f} ± {a['sd_ddof1']:.{dec}f}` ({len(a['values'])}/{n_all} seeds)"

    lines.append(f"## 1. {len(arms)}-Arm {n_s}-Seed Comparison (`mean ± SD, ddof=1`; Uniform Scrubbed `M_clean={scrub['clean_m']}` + Tight `nu_hi=4.2` Audit)")
    lines.append("")
    lines.append(
        "| Arm | Valid Niches V5 (Tight 4.2) | Distinct Text Clusters V5 (Tight 4.2, Jaccard 0.7) | Valid Niches V5 (Loose 6.5) | Archived Texts by Seed | Eval R_nat==0 (%) | Mean NLL (Archive) | Max / Top-8 u_det V5 (Tight 4.2) | Gram eRank | Vendi | KoLeo | Lag-10 Revisit | Bursts / Ret. / Outer Casc. | Total Evals (V=2 Fwds) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for a in arms:
        if a not in asum:
            continue
        s = asum[a]
        mx = s["max_u_detail_v5_tight42"]["mean"]
        t8 = s["top8_u_detail_v5_tight42"]["mean"]
        casc_str = (
            f"`{s['num_bursts']['mean']:.1f}` / `{retention_text(s)}` / `{cascade_text(a, s, summary.get('runs_of_other_configurations') or [])}`"
            if a == "llm_mut_cascading_efe"
            else "`0 / N/A / 0`"
        )
        lines.append(
            f"| **{ARM_DISPLAY_NAMES.get(a, a).format(clean_m=scrub['clean_m'])}** "
            f"| {_pm(a, 'valid_niches_v5_tight42', 1)} "
            f"| {_pm(a, 'valid_text_clusters_v5_tight42', 1)} "
            f"| {_pm(a, 'valid_niches_v5_loose65_archive', 1)} "
            f"| `{', '.join(str(int(v)) for v in s['num_archive_elites_raw']['values'])}` "
            f"| {_pm(a, 'eval_r_nat_tight42_zero_pct', 1)} "
            f"| {_pm(a, 'mean_nll', 2)} "
            f"| `{mx:.3f}` / `{t8:.3f}` "
            f"| {_pm(a, 'rbf_gram_erank', 1)} "
            f"| {_pm(a, 'vendi_cosine', 1)} "
            f"| {_pm(a, 'koleo_entropy', 3)} "
            f"| {_pm(a, 'lag10_revisit_rate', 3)} "
            f"| {casc_str} "
            f"| `{int(round(s['total_evals']['mean']))}` (`{int(round(s['total_view_forward_passes']['mean']))}`) |"
        )
    lines.append("")
    lines.append(
        "Archive columns use the seeds with an archive, effective rank, Vendi and KoLeo those with at least three archived texts; "
        "effective rank and Vendi grow with the number of archived texts. A Top-8 mean covers all valid niches where there are fewer than eight."
    )
    for a in arms:
        if a in asum and asum[a]["valid_niches_v5_loose65"]["values"] != asum[a]["valid_niches_v5_loose65_archive"]["values"]:
            s = asum[a]["valid_niches_v5_loose65"]
            lines.append(
                f"`{a}`: the run files count valid niches under the loose cap among texts of the last generations for a seed without "
                f"an archive, which gives `{s['mean']:.1f} ± {s['sd_ddof1']:.1f}` in place of {_pm(a, 'valid_niches_v5_loose65_archive', 1)}."
            )
    lines.append("")

    lines.append(f"## 2. Exact {n_s}-Seed Paired Comparisons (`2^{n_s}` Exact Sign-Flip & Paired t 95% CI, Raw Ratios)")
    lines.append("")
    lines.append("| Comparison | Metric | Arm A Mean | Arm B Mean | Raw Ratio | Paired Diff (A - B) | 95% Paired t CI | Wins (k/n) | Sign-Flip p (2-sided / 1-sided) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    pair_metrics = [
        ("mean_nll", "Mean NLL (lower better)", 2),
        ("valid_niches_v5_tight42", "Valid Niches V5 (Tight 4.2)", 2),
        ("valid_text_clusters_v5_tight42", "Distinct Text Clusters V5 (Tight 4.2)", 2),
        ("eval_r_nat_tight42_zero_pct", "Eval Tight R_nat==0 (%)", 1),
        ("max_u_detail_v5_tight42", "Max u_detail_v5 (Tight 4.2)", 3),
        ("top8_u_detail_v5_tight42", "Top-8 u_detail_v5 (Tight 4.2)", 3),
        ("rbf_gram_erank", "Whitened Gram eRank", 2),
        ("lag10_revisit_rate", "Lag-10 Revisit", 3),
    ]
    for comp_key, cdict in paired.items():
        disp_comp = comp_key.replace("__vs__", " vs ")
        for mk, mlbl, dec in pair_metrics:
            if mk not in cdict:
                continue
            p = cdict[mk].get("archive_seeds_only", cdict[mk])
            if p is None:
                lines.append(f"| `{disp_comp}` | {mlbl} | n/a (no seed with enough archived texts in both arms) | | | | | | |")
                continue
            hib = p["higher_is_better"]
            rv = p["raw_ratio_a_over_b"] if hib else p["raw_ratio_b_over_a"]
            rstr = f"`{rv:.2f}x`" if rv is not None else ("n/a" if max(abs(p["a_mean"]), abs(p["b_mean"])) <= 1e-12 else "`inf`")
            lines.append(
                f"| `{disp_comp}` | {mlbl} | `{p['a_mean']:.{dec}f}` | `{p['b_mean']:.{dec}f}` | {rstr} "
                f"| `{p['diff_mean']:+.{dec}f} ± {p['diff_sd']:.{dec}f}` "
                f"| `[{fmt(p['ci95_diff_lo'], f'+.{dec}f')}, {fmt(p['ci95_diff_hi'], f'+.{dec}f')}]` "
                f"| `{p['a_wins']}/{p['n']}` (ties `{p['ties']}`) "
                f"| `{p['p_two_sided']:.4f}` / `{p['p_one_sided']:.4f}` |"
            )
    lines.append("")

    # Section 3: Blind Top-16 Qualitative Coherence & Anti-Deepity Audit (Seed 42)
    lines.append("## 3. Blind Top-16 Qualitative Coherence & Anti-Deepity Audit (Seed 42)")
    lines.append("")
    if blind and "arms" in blind:
        for arm_b in ("llm_mut_cascading_efe", "madlibs_tight_nll"):
            if arm_b not in blind["arms"]:
                continue
            ba = blind["arms"][arm_b]
            lines.append(f"### 3.{1 if arm_b == 'llm_mut_cascading_efe' else 2} `{arm_b}` — Seed-42 Top-16 Realized Sentences")
            lines.append("")
            lines.append(
                f"- **Gibberish:** `{ba['gibberish_count']}/16 ({ba['gibberish_rate_pct']:.1f}%)` | "
                f"**Keyword Spam:** `{ba['keyword_spam_count']}/16 ({ba['keyword_spam_rate_pct']:.1f}%)` | "
                f"**Subword-SAE Illusion:** `{ba['subword_illusion_count']}/16 ({ba['subword_illusion_rate_pct']:.1f}%)` | "
                f"**Mad-Libs / Deepity Surrealism:** **`{ba['deepity_count']}/16 ({ba['deepity_rate_pct']:.1f}%)`** (H2 Gate `<= 15%`: **`{'PASS' if ba['deepity_rate_pct'] <= 15.0 else 'FAIL'}`**) | "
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
        for arm_b in ("llm_mut_cascading_efe", "madlibs_tight_nll"):
            elites = summary.get("seed42_top16", {}).get(arm_b, [])
            lines.append(f"### `{arm_b}` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Manual Audit)")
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

    # Section 4: Phase 5A ISTA Check
    lines.append("## 4. Phase 5A — 5-Step ISTA Sparse-Coding Admission Check (`W_dec` Grounded)")
    lines.append("")
    ista = p5.get("ista", {})
    if ista:
        lines.append(f"| Arm (Top-16 x {n_s} Seeds) | Peak-Token Verified Rate | Peak Top-1 Preserved | Peak Code Cosine | Peak Target Retention | Peak Recon MSE Improv. | Mean-Pooled Cosine |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm_i, idict in ista.items():
            pk = idict["peak_token_5seed"]
            pl = idict["mean_pooled_5seed"]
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

    # Section 5: Phase 5B Continual-Edit Retention (Table 5)
    lines.append(f"## 5. Phase 5B — Compositional UFR Continual-Edit Retention (Table 5, {n_s} Seeds, `ddof=1`)")
    lines.append("")
    ce = p5.get("continual_edit", {})
    if ce and "summary_5seed" in ce:
        ce_s = ce["summary_5seed"]
        lines.append("| Paradigm | Target Gain (`Delta_target`) | Unrelated SAE Drift (`Delta_unrel`) | Max Unrel. Drift | Prev.-Edited Forgetting | Change in Held-Out Corpus NLL (all edits) | Change in Edited Text's NLL (per edit) | Selectivity Ratio |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        def _ms(stat: dict[str, Any], spec: str, sd_spec: str) -> str:
            return "n/a" if stat["mean"] is None or not math.isfinite(stat["mean"]) else f"`{fmt(stat['mean'], spec)} ± {fmt(stat['sd_ddof1'], sd_spec)}`"

        for m_key, m_lbl in (
            ("track2_concept_dag", "**Track-2A Modular Proposition Library**"),
            ("continual_lora_sft", "Continual Rank-4 LoRA-SFT"),
            ("gcg_discrete_swap", "Random Token Swaps"),
            ("direct_objective_evolution", "Direct-Objective Evolution"),
        ):
            if m_key not in ce_s:
                continue
            ms = ce_s[m_key]
            by_seed = [r[m_key] for r in ce["per_seed"].values() if m_key in r]
            corpus_nll = summarize_seeds([corpus_nll_change(r) for r in by_seed])
            text_nll = summarize_seeds(
                [float(np.mean([st["extra"]["edited_artifact_nll_after"] - st["extra"]["edited_artifact_nll_before"] for st in r["steps"]])) for r in by_seed]
            )
            lines.append(
                f"| {m_lbl} "
                f"| {_ms(ms['mean_delta_target'], '+.4f', '.4f')} "
                f"| {_ms(ms['mean_delta_unrel'], '.5f', '.5f')} "
                f"| {_ms(ms['max_delta_unrel'], '.4f', '.4f')} "
                f"| {_ms(ms['mean_prev_edited_forgetting'], '.5f', '.5f')} "
                f"| {_ms(corpus_nll, '+.4f', '.4f')} "
                f"| {_ms(text_nll, '+.4f', '.4f')} "
                f"| {_ms(ms['selectivity_ratio'], '.1f', '.1f')} |"
            )
        lines.append("")
        library_start = (
            "the library reworks its own neutral sentence and sees the target only through the score"
            if ce.get("cold_start")
            else "the library replaces a neutral sentence by a stored text of the target or a variant of it"
        )
        lines.append(
            f"The target gains have different starting points: {library_start}, LoRA is probed on that text itself, which already "
            "activates the target, and the other two rework one neutral sentence."
        )
        if "token_swap_pool" not in ce:
            lines.append(
                "The row of the token swaps is one draw: its pool of tokens was taken from a vocabulary in an order that differs between "
                "processes, and another process gives other values."
            )
        lines.append("")

    # Section 6: Phase 5C Held-Out Cross-Family Transfer (Table 6)
    lines.append("## 6. Phase 5C — Held-Out Cross-Family Transfer Audit (Table 6: Unseen `Pythia-160M` & `GPT-2`)")
    lines.append("")
    cf = p5.get("cross_family", {})
    if cf and "models" in cf:
        lines.append("| Held-Out External Model Family | Evaluated Arm | Elites (Concepts) | Mean Target z-score (`± SD`) | Positive z % | Mean AUROC | Sign-Flip p over Texts (`2-sided` / `1-sided`) | Concept Means of z against Held-Out Null [95% t CI], 1-sided p |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for m_name, m_d in cf["models"].items():
            for arm_c in ("llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_loose_ref"):
                if arm_c not in m_d["arms"]:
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
        null_used = {r.get("zscore_null", "fit") for m_d in cf["models"].values() for r in m_d["arms"].values()}
        if "fit" in null_used:
            lines.append(
                "The z-score and its p are standardized by the null passages on which the probes were fitted. An unseen passage without the concept "
                "has a positive expected z-score then, so that they are no evidence of transfer; the AUROC and the last column use passages held out from the fit."
            )
        lines.append(NULL_SELECTION_NOTE)
        lines.append("The test over texts counts texts of one concept and seed as independent.")
        lines.append("")
        lines.append("AUROC of a language-model arm minus that of the templates on the concepts that both contain, one value per concept:")
        lines.append("")
        for m_d in cf["models"].values():
            for arm_c in ("llm_mut_cascading_efe", "llm_mut_flat_efe"):
                diffs = shared_concept_auroc_differences(m_d["arms"], arm_c)
                if len(diffs) < 2:
                    continue
                lo, hi = paired_t_ci95(diffs)
                lines.append(
                    f"- `{m_d['model_id']}`, `{arm_c}`: `{float(np.mean(diffs)):+.3f}` `[{lo:+.3f}, {hi:+.3f}]` over `{len(diffs)}` concepts, "
                    f"two-sided sign-flip p `{exact_sign_flip_pvalue(diffs)[0]:.2g}`"
                )
        lines.append("")

    s2 = summary.get("stage2") or {}
    if s2.get("factorial"):
        lines.extend(render_factorial_markdown(s2["factorial"]))
    lines.append("## Stage 2: Blinded Audit")
    lines.append("")
    if s2.get("blind_export"):
        be = s2["blind_export"]
        lines.append(f"Exported `{be['num_items']}` items (arm, seed, rank and concept hidden): `{be['items_csv']}`; key `{be['key_json']}`; rubric `{be['rubric_csv']}`; concept sheet `{be['concept_sheet_csv']}`.")
    else:
        lines.append("No blinded export in this invocation (`--export-blind-audit` or `audit.blind_export.enabled`).")
    br = s2.get("blind_ratings")
    if br:
        lines.append("")
        lines.append(f"Raters: `{br['raters']}`.")
        lines.append("")
        lines.append("| Arm | Items rated by all raters | Fluency rate | Concept-match rate | Pass rate (mean over raters) | Pass by every rater |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for a_k, d in br["rater_mean_per_arm"].items():
            lines.append(
                f"| `{a_k}` | `{d['n_items_all_raters']}` | `{d['fluency_rate']:.3f}` | `{d['concept_match_rate']:.3f}` "
                f"| `{d['pass_rate']:.3f}` | `{d['pass_all_raters_rate']:.3f}` |"
            )
        lines.append("")
        for pair, d in br["inter_rater"].items():
            lines.append(
                f"- `{pair}`: n=`{d['n_common']}`, Cohen's kappa fluency `{d['kappa_fluency']:.3f}`, "
                f"concept match `{d['kappa_concept_match']:.3f}`, pass `{d['kappa_pass']:.3f}`."
            )
    else:
        lines.append("")
        lines.append("No human ratings imported (`--import-blind-ratings RATER=CSV ...`); no audit rates are reported.")
    lines.append("")

    lines.append("## 7. Figure & Artifacts")
    lines.append("")
    lines.append(f"- Publication figure (visually verified): `{summary['output_files']['figure_png']}`")
    lines.append(f"- Summary JSON: `{summary['output_files']['summary_json']}`")
    lines.append(f"- Summary CSV: `{summary['output_files']['summary_csv']}`")
    lines.append("")
    return "\n".join(lines) + "\n"


def shared_concept_auroc_differences(arms: dict[str, Any], arm: str, control: str = "madlibs_loose_ref") -> list[float]:
    """AUROC of ``arm`` minus that of ``control`` for every concept that both contain."""
    ours, theirs = (arms.get(a, {}).get("per_concept_summary", {}) for a in (arm, control))
    return [float(ours[c]["auroc"]) - float(theirs[c]["auroc"]) for c in sorted(set(ours) & set(theirs))]


def retention_text(arm_summary: dict[str, Any]) -> str:
    """Burst retention in percent, with the stored count beside the recount where the two differ."""
    stored = arm_summary["burst_top1_retention"]["mean"]
    now = arm_summary.get("burst_top1_retention_recounted", {}).get("mean", stored)
    return f"{now*100:.0f}%" if abs(now - stored) < 1e-9 else f"{now*100:.0f}% recounted, {stored*100:.0f}% as stored"


def has_other_burst_settings(row: dict[str, Any]) -> bool:
    """Whether an entry of :func:`runs_of_other_configurations` counts bursts and cascades otherwise, or may do so."""
    changed = row.get("differs_in")
    return changed is None or bool({"evolution.rebase_unimproved_bursts", "evolution.register_burst_feedback"} & set(changed))


def cascade_text(arm: str, arm_summary: dict[str, Any], foreign_runs: Sequence[dict[str, Any]], unit: str = "") -> str:
    """Outer cascades per seed, marked if runs with other burst settings are among them; run files do not allow a recount."""
    stored = any(r["arm"] == arm and has_other_burst_settings(r) for r in foreign_runs)
    return f"{arm_summary['outer_cascades_all_time']['mean']:.1f}{unit}{' as stored' if stored else ''}"


def evaluate_verdicts(
    arm_summaries: dict[str, Any],
    paired: dict[str, Any],
    phase5_audits: dict[str, Any],
    blind_audit: dict[str, Any] | None,
    parity_audit: dict[str, Any],
    *,
    max_deepity_rate_pct: float = 15.0,
    foreign_runs: Sequence[dict[str, Any]] = (),
) -> dict[str, str]:
    # H2 Anti-Deepity Cure verdict
    max_dp = float(max_deepity_rate_pct)
    if blind_audit and "llm_mut_cascading_efe" in blind_audit.get("arms", {}):
        deep_pct = float(blind_audit["arms"]["llm_mut_cascading_efe"]["deepity_rate_pct"])
        subw_pct = float(blind_audit["arms"]["llm_mut_cascading_efe"]["subword_illusion_rate_pct"])
        coh_pct = float(blind_audit["arms"]["llm_mut_cascading_efe"]["coherent_rate_pct"])
        nll_c = arm_summaries.get("llm_mut_cascading_efe", {}).get("mean_nll", {}).get("mean", 99.0)
        if deep_pct <= max_dp and subw_pct <= max_dp and nll_c <= 4.25:
            h2_v = f"GO (DEEPITY CURED: {deep_pct:.1f}% <= {max_dp:.1f}% GATE, {coh_pct:.1f}% COHERENT, MEAN NLL={nll_c:.2f})"
        else:
            h2_v = f"NO-GO / PARTIAL (DEEPITY={deep_pct:.1f}%, SUBWORD={subw_pct:.1f}%, COHERENT={coh_pct:.1f}%, NLL={nll_c:.2f})"
    else:
        h2_v = "PENDING_BLIND_INSPECTION"

    # H3 Cascading vs Flat verdict (honestly distinguishing retention/cascades from matched-budget breadth tradeoff)
    c_vs_f = paired.get("llm_mut_cascading_efe__vs__llm_mut_flat_efe", {})
    t8 = c_vs_f.get("top8_u_detail_v5_tight42")
    if not t8:
        h3_v = "NOT RUN (needs llm_mut_cascading_efe and llm_mut_flat_efe on common seeds)"
    else:
        casc, flat = arm_summaries["llm_mut_cascading_efe"], arm_summaries["llm_mut_flat_efe"]
        stored_ret = casc["burst_top1_retention"]["mean"]
        ret = casc.get("burst_top1_retention_recounted", {}).get("mean", stored_ret)
        oc = casc.get("outer_cascades_all_time", {}).get("mean", 0.0)
        matched = bool(parity_audit.get("all_seeds_eval_match") and parity_audit.get("all_seeds_fwd_match"))
        others_hold = matched and oc > 0 and t8["diff_mean"] > 0.02 and t8["a_wins"] >= required_wins(int(t8["n"]))
        # The rule names the stored count of retained bursts; what it gives with the recount is stated beside it.
        outcome, recounted = ("GO" if others_hold and r >= 0.80 else "MIXED / PARTIAL" for r in (stored_ret, ret))
        note = "" if abs(ret - stored_ret) < 1e-9 else f" [limit of 80% applied to the stored count; {recounted} with the recount]"
        n_diff = casc["valid_niches_v5_tight42"]["mean"] - flat["valid_niches_v5_tight42"]["mean"]
        h3_v = (
            f"{outcome} ({'EVALS AND V=2 PASSES MATCHED' if matched else 'BUDGETS NOT MATCHED'}, "
            f"RETENTION={retention_text(casc)}{note}, OUTER CASCADES={cascade_text('llm_mut_cascading_efe', casc, foreign_runs, '/seed')}, "
            f"Top-8 u_det {t8['a_mean']:.3f} vs {t8['b_mean']:.3f}, difference {t8['diff_mean']:+.3f} "
            f"[{t8['a_wins']}/{t8['n']} seeds, p={t8['p_two_sided']:.3g}], NICHES {n_diff:+.1f} "
            f"AT {casc['total_evals']['mean']:,.0f} vs {flat['total_evals']['mean']:,.0f} EVALS)"
        )

    # H5 Compositional UFR & Cross-Family Transfer verdict. Its wording is that of the stored verdicts, where GCG names
    # the random token swaps.
    ce_p = phase5_audits.get("continual_edit", {}).get("paired_vs_track2", {})
    lora_unrel_wins = ce_p.get("continual_lora_sft", {}).get("mean_delta_unrel", {}).get("a_wins", 0)
    gcg_unrel_wins = ce_p.get("gcg_discrete_swap", {}).get("mean_delta_unrel", {}).get("a_wins", 0)
    lora_n = int(ce_p.get("continual_lora_sft", {}).get("mean_delta_unrel", {}).get("n", 0))
    gcg_n = int(ce_p.get("gcg_discrete_swap", {}).get("mean_delta_unrel", {}).get("n", 0))
    cf_models = phase5_audits.get("cross_family", {}).get("models", {})

    def _models_passed(arm: str) -> int:
        rows = [md.get("arms", {}).get(arm, {}) for md in cf_models.values()]
        return sum(
            r.get("mean_target_zscore", 0.0) > 0.0 and r.get("p_value_one_sided_gt0", 1.0) < 0.05 and r.get("mean_auroc", 0.5) > 0.60 for r in rows
        )

    cf_pass = _models_passed("llm_mut_cascading_efe")
    # The rule does not compare the arms: templates can pass it as well, and the text says how often they do.
    cf_text = f"CROSS-FAMILY {cf_pass}/{len(cf_models)} (templates by the same rule {_models_passed('madlibs_loose_ref')}/{len(cf_models)})"
    ista_v = phase5_audits.get("ista", {}).get("llm_mut_cascading_efe", {}).get("peak_token_5seed", {}).get("verified_concept_rate", {}).get("mean", 0.0)
    if not phase5_audits.get("continual_edit", {}).get("unrelated_drift_testable", True):
        h5_v = (
            f"NOT TESTED (the drift of separate texts is zero by construction), {cf_text}, "
            f"ISTA={ista_v*100:.1f}%"
        )
    elif (
        lora_n > 0
        and lora_unrel_wins >= required_wins(lora_n)
        and gcg_n > 0
        and gcg_unrel_wins >= required_wins(gcg_n)
        and cf_pass >= 1
        and ista_v >= 0.50
    ):
        h5_v = f"GO (MODULAR UFR BEATS LoRA {lora_unrel_wins}/{lora_n} & GCG {gcg_unrel_wins}/{gcg_n} ON DRIFT, {cf_text} p<0.05, ISTA={ista_v*100:.1f}%)"
    else:
        h5_v = f"MIXED / PARTIAL (vs LoRA {lora_unrel_wins}/{lora_n}, vs GCG {gcg_unrel_wins}/{gcg_n}, {cf_text}, ISTA={ista_v*100:.1f}%)"

    return {
        "h2_deepity_cure_verdict": h2_v,
        "h3_cascading_verdict": h3_v,
        "h5_compositional_ufr_verdict": h5_v,
    }


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3B (Option C / Track 2A) Deepity-Cure & Phase 5 Audits.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--arms", type=str, nargs="*", default=None)
    parser.add_argument("--outer-gens-cascading", type=int, default=None)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--skip-phase5", action="store_true")
    parser.add_argument("--blind-audit-json", type=str, default=None)
    parser.add_argument(
        "--with-factorial",
        action="store_true",
        help="Add the cure-factorial arms (fx_*) to the arm list (also YAML stage2.factorial).",
    )
    parser.add_argument(
        "--with-no-eot",
        action="store_true",
        help=f"Add the EoT re-test arm {NO_EOT_ARM} (also YAML stage2.no_eot_retest).",
    )
    parser.add_argument(
        "--export-blind-audit",
        nargs="?",
        const="",
        default=None,
        help="Write the blinded Top-k elite audit files (default dir: <out-dir>/blind_audit).",
    )
    parser.add_argument(
        "--import-blind-ratings",
        type=str,
        nargs="+",
        default=None,
        metavar="RATER=CSV",
        help="Filled rubric CSVs, one per rater, to score against the blinded key.",
    )
    parser.add_argument("--blind-key", type=str, default=None, help="Blinded key JSON (default: <out-dir>/blind_audit/blinded_key.json).")
    args = parser.parse_args()

    t_all = time.perf_counter()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    version = code_version()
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
    arms = [str(a) for a in (args.arms if args.arms else cfg["arms"])]
    s2_cfg = dict(cfg.get("stage2", {}) or {})
    if args.with_no_eot or bool(s2_cfg.get("no_eot_retest", False)):
        arms += [NO_EOT_ARM] if NO_EOT_ARM not in arms else []
    if args.with_factorial or bool(s2_cfg.get("factorial", False)):
        arms += [a for a in FACTORIAL_ARMS if a not in arms and FACTORIAL_ALIASES.get(a) not in arms]
    for a in arms:
        arm_run_spec(a)  # raises on an unknown arm name
    evo = cfg["evolution"]
    outer_gens_casc = int(args.outer_gens_cascading) if args.outer_gens_cascading is not None else int(evo["outer_gens_cascading"])

    nat_tight = build_nat_config(cfg["naturalness_tight"])
    nat_loose = build_nat_config(cfg["naturalness_loose"])

    pt_path = (REPO_ROOT / cfg["teacher"]["whitening_and_concepts_pt"]).resolve()
    whitening, raw_bank, teacher_meta = load_phase0_bank_readonly(pt_path)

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

    def _p3b_run_fp(arm: str, s: int) -> str:
        return run_fingerprint(arm, s, outer_gens_casc, cfg)

    def _can_resume_p3b(arm: str, s: int) -> bool:
        cp = _ckpt_path(arm, s)
        if not cp.exists():
            return False
        try:
            with open(cp, "r", encoding="utf-8") as f:
                return json.load(f).get("config_fingerprint") == _p3b_run_fp(arm, s)
        except Exception:
            return False

    scrub_ckpt_path = runs_dir / "sae_scrub_report.json"
    phase5_ckpt_path = runs_dir / "phase5_audits.json"
    p5_fp = hashlib.sha256(
        json.dumps({"seeds": seeds, "arms": arms, "outer_gens_casc": int(outer_gens_casc), "cfg": cfg}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]

    pending_runs = [
        (a, s)
        for s in seeds
        for a in arms
        if (not args.aggregate_only) and ((not args.resume) or (not _can_resume_p3b(a, s)))
    ]
    p5_cached_ok = False
    if args.resume and (not pending_runs) and phase5_ckpt_path.exists():
        try:
            with open(phase5_ckpt_path, "r", encoding="utf-8") as f:
                p5_cached_ok = json.load(f).get("config_fingerprint") == p5_fp
        except Exception:
            p5_cached_ok = False
    need_phase5 = (not args.aggregate_only) and (not args.skip_phase5) and (not p5_cached_ok)

    encoder = None
    clean_bank = None
    scrub_report_dict: dict[str, Any] = {}
    mutator: BaseLLMMutator | None = None

    if pending_runs or need_phase5 or not scrub_ckpt_path.exists():
        t_load = time.perf_counter()
        t_cfg = cfg["teacher"]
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
        assert sae.apply_b_dec_to_input is False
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
        clean_bank, scrub_rep = scrub_concept_bank(raw_bank, config=scrub_cfg, encoder=encoder)
        scrub_report_dict = scrub_rep.to_dict(include_all_features=True)
        atomic_write_json(scrub_ckpt_path, scrub_report_dict)
        print(
            f"[Phase 3B] Loaded Gemma-3-1B + GS2 16k in {time.perf_counter()-t_load:.2f}s | "
            f"SAE Scrubbed: {scrub_rep.original_m} -> {scrub_rep.clean_m} (dropped {scrub_rep.scrubbed_count})",
            flush=True,
        )

        # Verify zero trigger leakage in BaseLLMMutator prompts against scrubbed concept triggers
        clean_triggers = collect_trigger_tokens_from_bank(clean_bank.pos_top_tokens)
        leak_chk = verify_zero_prompt_trigger_leakage(clean_triggers)
        print(f"[Phase 3B] Mutator prompt trigger-leak check: {leak_chk}", flush=True)

        if any(arm_run_spec(a)["gen"] == "llm" for a, _ in pending_runs) or need_phase5:
            m_cfg = cfg["mutator"]
            t_m = time.perf_counter()
            # unified_batch decodes the four operators in one batch; its samples differ from those of the stored runs.
            mutator_cls = UnifiedBatchLLMMutator if bool(m_cfg.get("unified_batch", False)) else BaseLLMMutator
            mutator = mutator_cls.from_pretrained(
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
                    unified_sentence_stop=bool(m_cfg.get("unified_sentence_stop", False)),
                )
            )
            print(
                f"[Phase 3B] Loaded Gemma-3-270M mutator + KV prefix caches {mutator.cached_prefix_lengths} in {time.perf_counter()-t_m:.2f}s",
                flush=True,
            )

        if pending_runs:
            eot_v2 = MultiWrapperDiscreteEoT(encoder, DEFAULT_EOT_WRAPPERS_V2, naturalness_config=nat_tight)
            cache_clean = SharedBankTeacherCache(
                eot_v2, clean_bank, whitening, tau=float(t_cfg["tau"]), top_q=float(t_cfg["top_q"]), max_length=int(t_cfg["max_length"])
            )
            cache_raw = SharedBankTeacherCache(
                eot_v2, raw_bank, whitening, tau=float(t_cfg["tau"]), top_q=float(t_cfg["top_q"]), max_length=int(t_cfg["max_length"])
            )
            auditor = UniformPhase3BAuditor(
                encoder,
                clean_bank,
                whitening,
                nat_tight=nat_tight,
                nat_loose=nat_loose,
                tau=float(t_cfg["tau"]),
                top_q=float(t_cfg["top_q"]),
                max_length=int(t_cfg["max_length"]),
                char_rate=float(cfg["audit"]["smoothllm_char_rate"]),
                token_drop_count=int(cfg["audit"]["smoothllm_token_drop_count"]),
                **audit_diagnostics_kwargs(cfg["audit"]),
            )

            # Screened disjoint AtomicLexicon for Concept-DAG controls (raw & clean)
            dag_d = cfg["dag_substrate"]
            dag_cfg = ConceptDAGConfig(
                max_nodes=int(dag_d["max_nodes"]),
                max_depth=int(dag_d["max_depth"]),
                salience_threshold=float(dag_d["salience_threshold"]),
                elitism=int(dag_d["elitism"]),
                # A configuration without the key is one of the stored runs and keeps their operators.
                legacy_operators=bool(dag_d.get("legacy_operators", True)),
            )
            lex_raw = screen_lexicon_against_targets(
                AtomicLexicon.default(),
                collect_trigger_tokens_from_bank(raw_bank.pos_top_tokens),
                min_prefix_len=int(dag_d["min_prefix_len_screening"]),
            )
            assert lex_raw.verify_disjoint()
            realizer_raw = DeterministicRealizer(
                lex_raw, salience_threshold=float(dag_d["salience_threshold"]), max_words=int(dag_d["max_words"])
            )
            lex_clean = screen_lexicon_against_targets(
                AtomicLexicon.default(),
                clean_triggers,
                min_prefix_len=int(dag_d["min_prefix_len_screening"]),
            )
            assert lex_clean.verify_disjoint()
            realizer_clean = DeterministicRealizer(
                lex_clean, salience_threshold=float(dag_d["salience_threshold"]), max_words=int(dag_d["max_words"])
            )

            # Execute per seed: ALWAYS run llm_mut_cascading_efe FIRST so flat/madlibs match exact eval parity!
            ordered_arms = (
                (["llm_mut_cascading_efe"] if "llm_mut_cascading_efe" in arms else [])
                + [a for a in arms if a != "llm_mut_cascading_efe"]
            )
            for s in seeds:
                # Determine exact matched flat generations from this seed's cascading run
                casc_cp = _ckpt_path("llm_mut_cascading_efe", s)
                matched_flat_gens = compute_matched_flat_generations(
                    outer_gens=outer_gens_casc,
                    outer_pop=int(evo["outer_pop"]),
                    num_bursts=int(evo["max_bursts"]),
                    burst_gens=int(evo["burst_gens"]),
                    burst_pop=int(evo["burst_pop"]),
                )
                if casc_cp.exists() and args.resume:
                    with open(casc_cp, "r", encoding="utf-8") as f:
                        prev_c = json.load(f)
                    b_act = int(prev_c["metrics"]["num_bursts"])
                    matched_flat_gens = compute_matched_flat_generations(
                        outer_gens=outer_gens_casc,
                        outer_pop=int(evo["outer_pop"]),
                        num_bursts=b_act,
                        burst_gens=int(evo["burst_gens"]),
                        burst_pop=int(evo["burst_pop"]),
                    )

                for arm in ordered_arms:
                    cp = _ckpt_path(arm, s)
                    if args.resume and _can_resume_p3b(arm, s):
                        print(f"[Phase 3B] [RESUME/SKIP] {arm:22s} seed={s}", flush=True)
                        continue

                    spec = arm_run_spec(arm)
                    is_ref_casc = arm == "llm_mut_cascading_efe"
                    is_casc = bool(spec["cascading"])
                    is_llm = spec["gen"] == "llm"
                    run_gens = outer_gens_casc if is_casc else matched_flat_gens
                    run_nat = nat_loose if spec["band"] == "loose" else nat_tight
                    run_cache = cache_raw if spec["bank"] == "raw" else cache_clean
                    run_views = int(spec["eot_views"])

                    print(
                        f"[Phase 3B] [RUN] {arm:22s} seed={s:4d} (gens={run_gens}, pop={evo['outer_pop']}, "
                        f"bursts={evo['max_bursts'] if is_casc else 0}, nu_hi={run_nat.nu_hi})...",
                        flush=True,
                    )

                    run_cfg = Track2CascadingConfig(
                        mode="cascading_efe" if is_casc else "flat_branching",
                        seed=s,
                        outer_gens=run_gens,
                        outer_pop=int(evo["outer_pop"]),
                        outer_parents=int(evo["outer_parents"]),
                        outer_elitism=int(evo["outer_elitism"]),
                        lambda_epi=float(evo["lambda_epi"]),
                        lambda_prag=float(evo["lambda_prag"]),
                        boltzmann_beta=float(evo["boltzmann_beta"]),
                        stochastic_selection=bool(evo["stochastic_selection"]),
                        alpha_nat=float(evo["alpha_nat"]),
                        branch_interval=int(evo["branch_interval"]),
                        branch_inject_count=int(evo["branch_inject_count"]),
                        random_parent_scores=bool(evo.get("random_parent_scores", False)),
                        uniform_niche_parents=bool(evo.get("uniform_niche_parents", False)),
                        outer_eot_views=run_views,
                        burst_eot_views=run_views,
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
                        # As for the operators, a configuration without the next three keys is one of the stored runs.
                        rebase_unimproved_bursts=bool(evo.get("rebase_unimproved_bursts", True)),
                        rescore_frontier_from_mean=bool(evo.get("rescore_frontier_from_mean", True)),
                        register_burst_feedback=bool(evo.get("register_burst_feedback", False)),
                        slots_per_niche=int(evo["slots_per_niche"]),
                        margin_threshold=float(evo["margin_threshold"]),
                        max_frontier_size=int(evo["max_frontier_size"]),
                        rank_by=str(evo["rank_by"]),
                        tau_dup=float(evo["tau_dup"]),
                        clone_cos_threshold=float(evo["clone_cos_threshold"]),
                        clone_deadband=float(evo["clone_deadband"]),
                        min_r_nat=float(evo["min_r_nat"]),
                    )

                    observer_cls = RandomNoveltyObserver if evo.get("random_novelty", False) else WhitenedBatchRffBlrObserver
                    observer = observer_cls(
                        whitening=whitening,
                        num_features=int(evo["rff_dim"]),
                        sigma0_sq=float(evo["sigma0_sq"]),
                        alpha_jit=float(evo["alpha_jit"]),
                        cholesky_refresh_interval=int(evo["cholesky_refresh_interval"]),
                        seed=s,
                        device="cpu",
                    )

                    if is_llm:
                        assert mutator is not None
                        hooks, _ = build_llm_mutator_hooks(mutator)
                    elif spec["lex"] == "raw":
                        hooks = build_concept_dag_hooks(lex_raw, realizer_raw, dag_cfg)
                    else:
                        hooks = build_concept_dag_hooks(lex_clean, realizer_clean, dag_cfg)

                    # Capture last 5 outer generations' texts for uniform late-population & sparse-archive audit
                    late_pop_buf: list[str] = []
                    outer_call_counter = [0]

                    def _eval_with_capture(
                        texts: Sequence[str],
                        *,
                        eot_views: int = 2,
                        target_concept_idx: int | None = None,
                        _cache=run_cache,
                        _nat=run_nat,
                        _rg=run_gens,
                    ) -> Track2BatchEval:
                        if target_concept_idx is None:
                            outer_call_counter[0] += 1
                            if outer_call_counter[0] > max(0, _rg - 5):
                                late_pop_buf.extend(str(t) for t in texts)
                        return _cache.evaluate_batch(
                            texts, nat_cfg=_nat, eot_views=eot_views, target_concept_idx=target_concept_idx
                        )

                    runner_cls = RecordingRunner if is_llm and not is_casc else Track2CascadingRunner
                    runner = runner_cls(run_cfg, hooks, _eval_with_capture, observer)
                    run_res = runner.run()

                    if is_ref_casc:
                        b_act = len(run_res.burst_records)
                        matched_flat_gens = compute_matched_flat_generations(
                            outer_gens=outer_gens_casc,
                            outer_pop=int(evo["outer_pop"]),
                            num_bursts=b_act,
                            burst_gens=int(evo["burst_gens"]),
                            burst_pop=int(evo["burst_pop"]),
                        )

                    rec = auditor.audit_run(
                        arm=arm,
                        seed=s,
                        run_res=run_res,
                        late_pop_texts=late_pop_buf,
                        top_k_elites=int(cfg["audit"]["blind_audit_top_k"]),
                    )
                    if is_llm and mutator is not None:
                        rec["mutator_stats_cumulative"] = mutator.stats_dict()
                    if isinstance(runner, RecordingRunner):
                        rec["selection_record"] = runner.selection_record()
                    rec["engine"] = {  # what the engine was given, not what the configuration says
                        **{k: getattr(run_cfg, k) for k in ("random_parent_scores", "uniform_niche_parents", "lambda_epi", "lambda_prag", "branch_inject_count",
                                                            "strict_nll_parent_mask", "nll_gate_block_penalty")},
                        "random_novelty": bool(evo.get("random_novelty", False)),
                    }
                    rec["code_version"] = version

                    rec["config_fingerprint"] = _p3b_run_fp(arm, s)
                    atomic_write_json(cp, rec)
                    m = rec["metrics"]
                    print(
                        f"[Phase 3B] [DONE] {arm:22s} seed={s:4d} | wall={rec['total_wall_time_s']:5.1f}s "
                        f"| evals={m['total_evals']:4d} (V2={m['total_view_forward_passes']:4d}) "
                        f"| nichesV5_4.2={m['valid_niches_v5_tight42']:2d} (loose6.5={m['valid_niches_v5_loose65']:2d}) "
                        f"| NLL={m['mean_nll']:.2f} Rnat0={m['eval_r_nat_tight42_zero_pct']:5.1f}% "
                        f"| Top8_V5={m['top8_u_detail_v5_tight42']:.3f} | bursts={m['num_bursts']} "
                        f"ret={m['burst_top1_retention']*100:.0f}% outerCasc={m['outer_cascades_all_time']}",
                        flush=True,
                    )
    else:
        with open(scrub_ckpt_path, "r", encoding="utf-8") as f:
            scrub_report_dict = json.load(f)

    # Load ALL completed per-(arm, seed) checkpoints
    runs_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for a in ALL_ARMS:
        smap: dict[int, dict[str, Any]] = {}
        for s in seeds:
            cp = _ckpt_path(a, s)
            if cp.exists():
                with open(cp, "r", encoding="utf-8") as f:
                    smap[s] = json.load(f)
        if smap:
            runs_by_arm[a] = smap
    add_recounted_retention(runs_by_arm)
    foreign_runs = runs_of_other_configurations(runs_by_arm, cfg, outer_gens_casc, sorted((PKG_ROOT / "configs").glob("phase3b*.yaml")))
    for row in foreign_runs:
        print(f"[Phase 3B] {row['arm']} seeds {row['seeds']}: runs of {row['config']}, not of this configuration", flush=True)

    # Phase 5 Validation Audits (ISTA + Continual-Edit Retention + Cross-Family Transfer)
    phase5_audits: dict[str, Any] = {}
    if phase5_ckpt_path.exists() and (p5_cached_ok or args.aggregate_only):
        with open(phase5_ckpt_path, "r", encoding="utf-8") as f:
            phase5_audits = json.load(f)
        print(f"[Phase 3B] Loaded cached Phase 5 audits from {to_repo_rel_posix(phase5_ckpt_path)}", flush=True)
    elif need_phase5:
        assert encoder is not None and clean_bank is not None and mutator is not None
        p5_cfg = cfg["phase5_validation"]
        ref_texts, val_texts, ref_src = load_reference_corpus(
            n_ref=int(p5_cfg.get("cross_family_ref_n", 1024)), n_val=256, seed=42
        )
        # Without the key the null passages are those the positives leave over, as in the stored runs.
        n_null = int(p5_cfg.get("cross_family_null_n", 0))
        reserved_null = reserve_null_passages(n_null, [*ref_texts, *val_texts], ref_src) if n_null else []
        print(f"[Phase 3B] Running Phase 5 Validation Audits (corpus: {ref_src})...", flush=True)
        t_p5 = time.perf_counter()

        ista_res = run_ista_audit(
            encoder,
            clean_bank,
            runs_by_arm,
            seeds,
            n_steps=int(p5_cfg["ista_n_steps"]),
            lr=float(p5_cfg["ista_lr"]),
            top_k_per_seed=int(p5_cfg["ista_top_k_per_seed"]),
        )
        teacher_tau = float(cfg["teacher"]["tau"])
        ce_res = run_continual_edit_audit(
            encoder, clean_bank, whitening, mutator, runs_by_arm, val_texts, seeds, p5_cfg, tau=teacher_tau
        )
        cf_res = run_cross_family_transfer_audit(
            encoder, clean_bank, whitening, runs_by_arm, ref_texts, seeds, p5_cfg, tau=teacher_tau, reserved_null=reserved_null
        )
        phase5_audits = {
            "config_fingerprint": p5_fp,
            "corpus_source": ref_src,
            "wall_time_s": round(time.perf_counter() - t_p5, 2),
            "ista": ista_res,
            "continual_edit": ce_res,
            "cross_family": cf_res,
        }
        atomic_write_json(phase5_ckpt_path, phase5_audits)
        print(f"[Phase 3B] Phase 5 Audits finished in {phase5_audits['wall_time_s']:.1f}s.", flush=True)

    # Exact parity audit across all seeds
    per_seed_parity: dict[str, Any] = {}
    all_eval_ok = True
    all_fwd_ok = True
    for s in seeds:
        if "llm_mut_cascading_efe" in runs_by_arm and s in runs_by_arm["llm_mut_cascading_efe"]:
            c_m = runs_by_arm["llm_mut_cascading_efe"][s]["metrics"]
            row_p = {
                "cascading_evals": int(c_m["total_evals"]),
                "cascading_fwds": int(c_m["total_view_forward_passes"]),
            }
            for other in ("llm_mut_flat_efe", "madlibs_tight_nll", "madlibs_loose_ref", *FACTORIAL_ARMS):
                if other in runs_by_arm and s in runs_by_arm[other]:
                    om = runs_by_arm[other][s]["metrics"]
                    em = int(om["total_evals"]) == int(c_m["total_evals"])
                    fm = int(om["total_view_forward_passes"]) == int(c_m["total_view_forward_passes"])
                    row_p[f"{other}_eval_match"] = em
                    row_p[f"{other}_fwd_match"] = fm
                    all_eval_ok = all_eval_ok and em
                    all_fwd_ok = all_fwd_ok and fm
            per_seed_parity[str(s)] = row_p
    parity_audit = {
        "all_seeds_eval_match": bool(all_eval_ok),
        "all_seeds_fwd_match": bool(all_fwd_ok),
        "per_seed": per_seed_parity,
    }

    blind_seed = int(cfg["audit"]["blind_audit_seed"])
    seed42_top16 = {
        a: runs_by_arm[a][blind_seed].get("top_elites", [])
        for a in ALL_ARMS
        if a in runs_by_arm and blind_seed in runs_by_arm[a]
    }

    # Optional manually verified Seed-42 blind audit JSON — validate realized texts match current run (A10)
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

    arm_summaries, paired_comps = compute_5seed_statistics(runs_by_arm, seeds)

    # Stage 2 control 4: blinded human audit of the Top-k elites of every arm and seed.
    be_cfg = dict((cfg["audit"].get("blind_export") or {}))
    blind_dir_default = out_dir / "blind_audit"
    blind_export_info: dict[str, Any] | None = None
    if args.export_blind_audit is not None or bool(be_cfg.get("enabled", False)):
        b_dir = Path(args.export_blind_audit) if args.export_blind_audit else blind_dir_default
        if not b_dir.is_absolute():
            b_dir = (REPO_ROOT / b_dir).resolve()
        blind_export_info = export_blinded_audit(
            {a: {s: runs_by_arm[a][s].get("top_elites", []) for s in seeds if s in runs_by_arm[a]} for a in runs_by_arm},
            b_dir,
            shuffle_seed=int(be_cfg.get("shuffle_seed", 20261209)),
            top_k=int(be_cfg.get("top_k", cfg["audit"]["blind_audit_top_k"])),
            extra={"phase": "phase3b_deepity_cure", "seeds": seeds},
        )
        blind_export_info = {k: (to_repo_rel_posix(Path(v)) if k != "num_items" else v) for k, v in blind_export_info.items()}
        print(f"[Phase 3B] Blinded audit export: {blind_export_info}", flush=True)
    blind_ratings: dict[str, Any] | None = None
    if args.import_blind_ratings:
        key_path = Path(args.blind_key) if args.blind_key else (blind_dir_default / "blinded_key.json")
        rater_paths: dict[str, str] = {}
        for item in args.import_blind_ratings:
            if "=" not in item:
                raise ValueError(f"--import-blind-ratings expects RATER=CSV, got {item!r}")
            r_name, r_path = item.split("=", 1)
            rater_paths[r_name] = r_path
        blind_ratings = import_blinded_ratings(key_path, rater_paths)
        atomic_write_json(out_dir / "blind_audit_ratings.json", blind_ratings)

    # Stage 2 control 3: cure factorial (runs only when every cell of a design is present).
    fact_extra: dict[str, dict[str, dict[int, float]]] = {}
    if blind_ratings and blind_ratings.get("raters"):
        for col in ("fluency_rate", "concept_match_rate", "pass_rate"):
            per: dict[str, dict[int, list[float]]] = {}
            for r_name in blind_ratings["raters"]:
                for a_k, by_s in blind_ratings["per_rater"][r_name]["per_arm_seed"].items():
                    for s_k, d in by_s.items():
                        per.setdefault(a_k, {}).setdefault(int(s_k), []).append(float(d[col]))
            fact_extra[f"blind_{col}"] = {a_k: {s_k: float(np.mean(v)) for s_k, v in by_s.items()} for a_k, by_s in per.items()}
    factorial = compute_factorial_analysis(runs_by_arm, seeds, extra_values=fact_extra)

    max_deepity_pct = float(cfg["audit"].get("h2_max_deepity_rate_pct", 15.0))
    verdicts = evaluate_verdicts(
        arm_summaries,
        paired_comps,
        phase5_audits,
        blind_audit,
        parity_audit,
        max_deepity_rate_pct=max_deepity_pct,
        foreign_runs=foreign_runs,
    )

    summary_json_path = out_dir / "summary.json"
    summary_csv_path = out_dir / "summary.csv"
    report_md_path = out_dir / "PHASE3B_DEEPITY_CURE_REPORT.md"
    fig_png_path = figs_dir / "phase3b_deepity_cure.png"

    present_arms = [a for a in ALL_ARMS if a in arm_summaries]
    total_wall = round(time.perf_counter() - t_all, 2)
    cum_run_wall = round(
        sum(float(d.get("total_wall_time_s", 0.0)) for smap in runs_by_arm.values() for d in smap.values()), 2
    )

    scrub_compact = {k: v for k, v in scrub_report_dict.items() if k not in ("kept_features", "scrubbed_features")}
    summary_payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": str(exp_cfg["name"]),
        "config_path": to_repo_rel_posix(cfg_path),
        "whitening_and_concepts_pt": to_repo_rel_posix(pt_path),
        "teacher_meta": teacher_meta,
        "mutator_model_id": str(cfg["mutator"]["model_id"]),
        "sae_scrub_summary": scrub_compact,
        "seeds": seeds,
        "arms_executed": present_arms,
        "runs_of_other_configurations": foreign_runs,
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
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comps,
        "seed42_top16": seed42_top16,
        "blind_top16_audit": blind_audit,
        "phase5_audits": phase5_audits,
        "stage2": {
            "factorial": factorial,
            "blind_export": blind_export_info,
            "blind_ratings": blind_ratings,
        },
        "provenance": build_provenance(
            {"cfg": cfg, "seeds": seeds, "arms": arms, "outer_gens_casc": outer_gens_casc},
            repo_root=REPO_ROOT,
            upstream={
                _ckpt_path(row["arm"], s).name: hashlib.sha256(_ckpt_path(row["arm"], s).read_bytes()).hexdigest()
                for row in foreign_runs
                for s in row["seeds"]
            },
        ),
    }

    report_md = render_markdown_report(summary_payload)  # before any file is replaced
    plot_phase3b_figure(
        fig_png_path, [a for a in present_arms if a not in FACTORIAL_ARMS], arm_summaries, phase5_audits, blind_audit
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
        f"[Phase 3B] COMPLETE in {total_wall:.1f}s (cum runs {cum_run_wall:.1f}s) | "
        f"zero_leak_audit: passed={leak_res['passed']} (scanned={leak_res['scanned_files']}, hits={leak_res['leak_count']})",
        flush=True,
    )
    if not leak_res["passed"]:
        raise RuntimeError(f"Privacy/path leak detected: {leak_res['hits']}")


if __name__ == "__main__":
    main()

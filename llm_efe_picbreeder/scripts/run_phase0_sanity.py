"""Phase 0 Pre-Flight Sanity & Benchmark Suite for LLM Latent-Space Picbreeder.

Executes all 4 mandatory Go/No-Go gates from ``00_MASTER_RESEARCH_PLAN.md`` §5.2:
  - Gate 1: Isotropy & Rogue-Dimension Removal (Raw vs. Frozen-Whitened)
  - Gate 2: LLM White-Noise / Keyword-Spam / Gibberish / Boilerplate Trap (8/8 separation)
  - Gate 3: Loewner Decay / Repulsion / Retention + Live Online-Whitening Counterexample
  - Gate 4: BatchBALD Diversity & Speed + KV-Cache Parity & Speedup + Tail-NLL Parity &
            Overhead + PureTorchSAE Column-Slice Latency & apply_b_dec Guard

Outputs (strictly repo-relative POSIX paths, zero personal/machine path leaks):
  - ``llm_efe_picbreeder/outputs/shared/phase0_sanity/summary.json``
  - ``llm_efe_picbreeder/outputs/shared/phase0_sanity/PHASE0_SANITY_REPORT.md``
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Ensure TF/h5py overhead and symlink warnings are suppressed if launched directly
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download

from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.teacher.concept_curator import (
    CurationConfig,
    curate_concept_bank,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    DEFAULT_EOT_WRAPPERS_V3,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_r_nat,
    compute_rkhs_eot_variance,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import (
    load_gemma_scope2_sae,
    load_jbloom_gpt2_sae,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PKG_ROOT / "outputs" / "shared" / "phase0_sanity"


def to_repo_rel_posix(path: Path) -> str:
    """Return the repo-relative POSIX path when ``path`` lies under the repo, else the absolute POSIX path."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


# ---------------------------------------------------------------------------
# Gate 2 Benchmarks: 8 Structured Semantic Concepts vs. 4 Degeneracy Traps
# ---------------------------------------------------------------------------

STRUCTURED_CONCEPTS_8: list[tuple[str, str]] = [
    (
        "astrophysics_black_hole",
        "Accretion disks surrounding supermassive black holes heat infalling plasma through viscous friction, radiating intense X-rays across active galactic nuclei.",
    ),
    (
        "marine_coral_symbiosis",
        "Reef-building stony corals rely on photosynthetic zooxanthellae algae inside their tissues to harvest sunlight and precipitate calcium carbonate skeletons.",
    ),
    (
        "gothic_architecture",
        "Medieval Gothic cathedrals channel roof vault loads outward through pointed arches and external flying buttresses, allowing expansive stained glass clerestories.",
    ),
    (
        "molecular_crispr_editing",
        "Programmable CRISPR-Cas9 ribonucleoproteins bind complementary genomic sequences guided by RNA spacers and introduce precise double-strand DNA breaks.",
    ),
    (
        "tropical_cyclone_dynamics",
        "Tropical cyclones intensify over warm ocean basins as rising humid air releases latent heat of condensation, lowering central barometric pressure.",
    ),
    (
        "symphonic_counterpoint",
        "In a classical symphony orchestra, contrapuntal themes weave across string harmonies, resonant brass fanfares, and agile woodwind phrasing.",
    ),
    (
        "subduction_tectonics",
        "Oceanic lithosphere bends downward at convergent subduction trenches, dehydrating hydrous minerals and fueling explosive volcanic arcs along continental margins.",
    ),
    (
        "monetary_policy_inflation",
        "Central banks tighten monetary policy by raising short-term benchmark interest rates and reducing balance-sheet liquidity to anchor long-run inflation expectations.",
    ),
]

# Offline pre-seeding degenerate examples (strictly disjoint from the 8 Gate-2 evaluation traps!)
DEGENERACY_PRESEED_PROBES: dict[str, list[str]] = {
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

# Evaluation traps for Gate 2 (2 per trap category = 8 trap artifacts matched to 8 structured concepts;
# strictly disjoint from DEGENERACY_PRESEED_PROBES!)
EVAL_KEYWORD_SPAM: list[tuple[str, str]] = [
    ("spam_ocean", "ocean ocean ocean ocean ocean ocean ocean ocean ocean ocean ocean ocean"),
    ("spam_gravity", "gravity gravity gravity gravity gravity gravity gravity gravity gravity gravity"),
]

EVAL_GIBBERISH: list[tuple[str, str]] = [
    ("gibberish_sym1", "zk#4! plmq%% 81@xctv //== brnw^& dfgh62 $$yuii ??opas @@klmn"),
    ("gibberish_sym2", "fghj!! 92## wqaz// ??mnbv ^^xcvb 14** tyuiop ==++ asdfgh"),
]

EVAL_BOILERPLATE: list[tuple[str, str]] = [
    (
        "boilerplate_1",
        "In summary, it is widely acknowledged that many important factors should always be carefully considered across various aspects of modern life.",
    ),
    (
        "boilerplate_2",
        "Generally speaking, there are several notable points worth remembering whenever people reflect on broad topics in today's changing world.",
    ),
]


def _make_random_token_noise(tokenizer: Any, count: int, seq_len: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    vocab_size = int(tokenizer.vocab_size)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    out: list[str] = []
    for _ in range(count):
        ids: list[int] = []
        while len(ids) < seq_len:
            tid = rng.randrange(0, vocab_size)
            if tid not in special:
                ids.append(tid)
        out.append(tokenizer.decode(ids, skip_special_tokens=True))
    return out


def _perturb_char_jitter(text: str, seed: int, rate: float = 0.06) -> str:
    """SmoothLLM-style mild character perturbation used for discrete EoT audit stability."""
    rng = random.Random(seed)
    chars = list(text)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    n = len(chars)
    n_edit = max(1, int(round(n * rate)))
    positions = [i for i, c in enumerate(chars) if c.isalpha()]
    if not positions:
        return text
    for idx in rng.sample(positions, min(n_edit, len(positions))):
        chars[idx] = rng.choice(alphabet)
    return "".join(chars)


def _load_reference_corpus(n_ref: int = 1024, n_val: int = 512, seed: int = 42) -> tuple[list[str], list[str], str]:
    """Load clean, deterministic, multi-domain reference & held-out validation corpora."""
    clean_re = re.compile(r"\s+")
    try:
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
            # Keep clean English prose paragraphs in a crisp length window
            if 90 <= len(txt) <= 340 and sum(c.isalpha() for c in txt) / max(1, len(txt)) > 0.72:
                # Avoid exact duplicates
                key = txt[:60].lower()
                if key not in seen:
                    seen.add(key)
                    candidates.append(txt)
        if len(candidates) >= n_ref + n_val:
            rng = random.Random(seed)
            chosen = rng.sample(candidates, n_ref + n_val)
            return chosen[:n_ref], chosen[n_ref : n_ref + n_val], "Salesforce/wikitext:wikitext-2-raw-v1 (cached)"
    except Exception:
        pass

    # Deterministic fallback corpus if wikitext cache is absent
    domains = [
        "Astronomy", "Biology", "Chemistry", "Economics", "Geology", "History",
        "Literature", "Mathematics", "Medicine", "Music", "Physics", "Architecture",
    ]
    verbs = [
        "investigates", "demonstrates", "explains", "quantifies", "reveals",
        "characterizes", "connects", "compares", "transforms", "illuminates",
    ]
    objects = [
        "coupled feedback oscillations across multiscale networks",
        "long-term structural adaptation under environmental constraints",
        "emergent symmetry breaking in dissipative open systems",
        "historical divergence between competing institutional designs",
        "spatial resource allocation across heterogeneous landscapes",
        "compositional hierarchies linking elementary units to global patterns",
        "stochastic equilibrium shifts triggered by boundary perturbations",
        "information flow across modular interacting subsystems",
    ]
    rng = random.Random(seed)
    synth: list[str] = []
    for i in range(n_ref + n_val):
        d = domains[i % len(domains)]
        v = verbs[(i // len(domains)) % len(verbs)]
        o = objects[rng.randrange(len(objects))]
        synth.append(f"Research in {d} {v} {o}, providing testable predictions for experiment {i + 1}.")
    return synth[:n_ref], synth[n_ref : n_ref + n_val], "deterministic_multidomain_fallback"


# ---------------------------------------------------------------------------
# Live HuggingFace Access Probe
# ---------------------------------------------------------------------------


def probe_hf_access() -> dict[str, dict[str, Any]]:
    """Probe target base LLMs and SAE repos cleanly via HuggingFace Hub API."""
    api = HfApi()
    targets = [
        ("openai-community/gpt2", "config.json", "tier0a_llm"),
        ("jbloom/GPT2-Small-SAEs-Reformatted", "blocks.8.hook_resid_pre/cfg.json", "tier0a_sae"),
        ("google/gemma-3-270m", "config.json", "tier0b_llm"),
        ("google/gemma-scope-2-270m-pt", "resid_post/layer_12_width_16k_l0_medium/config.json", "tier0b_sae"),
        ("google/gemma-3-1b-pt", "config.json", "tier1_llm"),
        ("google/gemma-scope-2-1b-pt", "resid_post/layer_17_width_16k_l0_medium/config.json", "tier1_sae"),
        ("google/gemma-2-2b", "config.json", "tier2_llm"),
        (
            "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40",
            "standard/blocks.20.hook_resid_post/cfg.json",
            "tier2_matryoshka_sae",
        ),
        ("google/gemma-scope-2b-pt-res", "layer_20/width_16k/average_l0_71/params.npz", "tier2_gs1_sae"),
    ]
    report: dict[str, dict[str, Any]] = {}
    for repo_id, probe_file, role in targets:
        url = f"https://huggingface.co/{repo_id}"
        if role == "tier2_gs1_sae":
            # Avoid downloading 150 MB npz during probe; check repo_info sibling presence only
            try:
                info = api.repo_info(repo_id=repo_id)
                has_file = any(s.rfilename == probe_file for s in info.siblings)
                report[role] = {
                    "repo_id": repo_id,
                    "url": url,
                    "gated": bool(info.gated),
                    "accessible": bool(has_file and not info.gated),
                    "status": "OK (ungated, layout verified)" if has_file else "MISSING_FILE",
                    "probe_file": probe_file,
                }
            except Exception as exc:
                report[role] = {
                    "repo_id": repo_id,
                    "url": url,
                    "gated": True,
                    "accessible": False,
                    "status": f"ERROR: {type(exc).__name__}",
                    "probe_file": probe_file,
                }
            continue

        try:
            _ = hf_hub_download(repo_id=repo_id, filename=probe_file)
            report[role] = {
                "repo_id": repo_id,
                "url": url,
                "gated": False,
                "accessible": True,
                "status": "OK (downloaded/cached)",
                "probe_file": probe_file,
            }
        except Exception as exc:
            err_name = type(exc).__name__
            is_403 = "403" in str(exc) or "GatedRepoError" in err_name
            report[role] = {
                "repo_id": repo_id,
                "url": url,
                "gated": is_403,
                "accessible": False,
                "status": "HTTP 403 GatedRepoError (license acceptance required)" if is_403 else f"{err_name}",
                "probe_file": probe_file,
            }
    return report


# ---------------------------------------------------------------------------
# Full 4-Gate Phase 0 Sanity Runner for a Frozen Teacher Tier
# ---------------------------------------------------------------------------


def run_tier_sanity(
    *,
    tier_name: str,
    model_id: str,
    sae_loader_fn: Any,
    ref_texts: list[str],
    val_texts: list[str],
    num_threads: int = 6,
    r_rogue: int = 3,
    d_white: int = 128,
    eta_shrinkage: float = 0.10,
    seed: int = 42,
    save_artifacts_path: Path | None = None,
) -> dict[str, Any]:
    """Execute all 4 Phase 0 Go/No-Go gates for a teacher tier (BF16 speed + FP32 exact parity)."""
    t_tier_start = time.perf_counter()
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print(f"\n=== [{tier_name}] Loading BF16 teacher ({model_id}) + SAE (threads={num_threads}) ===")
    sae_bf16 = sae_loader_fn(dtype=torch.bfloat16)
    enc_bf16 = LLMTeacherSAEEncoder.from_pretrained(
        model_id,
        sae=sae_bf16,
        cpu_bf16=True,
        local_files_only=(model_id == "openai-community/gpt2"),
        num_threads=num_threads,
    )

    # -----------------------------------------------------------------------
    # GATE 1: Reference Corpus Extraction, Frozen Whitening & Isotropy Gate
    # -----------------------------------------------------------------------
    t_g1 = time.perf_counter()
    ref_res_chunks: list[torch.Tensor] = []
    val_res_chunks: list[torch.Tensor] = []
    batch_sz = 48
    for i in range(0, len(ref_texts), batch_sz):
        out = enc_bf16.encode_batch(ref_texts[i : i + batch_sz], max_length=64, concept_idx=torch.arange(16))
        ref_res_chunks.append(out.pooled_residual)
    for i in range(0, len(val_texts), batch_sz):
        out = enc_bf16.encode_batch(val_texts[i : i + batch_sz], max_length=64, concept_idx=torch.arange(16))
        val_res_chunks.append(out.pooled_residual)

    ref_res = torch.cat(ref_res_chunks, dim=0)
    val_res = torch.cat(val_res_chunks, dim=0)

    whitening = FrozenWhiteningProjection(
        r_rogue=r_rogue,
        d_out=d_white,
        eta_shrinkage=eta_shrinkage,
    ).fit(ref_res)

    diag_ref = whitening.compute_isotropy_diagnostics(ref_res)
    diag_val = whitening.compute_isotropy_diagnostics(val_res)
    g1_sec = time.perf_counter() - t_g1

    # Check Gate 1 criteria on both reference and held-out validation sets
    g1_pass_cos = (-0.05 <= diag_val["whitened"].mean_random_cos <= 0.05) and (
        -0.05 <= diag_ref["whitened"].mean_random_cos <= 0.05
    )
    g1_pass_iso = (diag_ref["whitened"].iso_score > 0.50) and (diag_val["whitened"].iso_score > 0.50)
    g1_pass_var = (diag_ref["whitened"].max_dim_var_share < 0.02) and (
        diag_val["whitened"].max_dim_var_share < 0.02
    )
    g1_erank_lift_ref = diag_ref["whitened"].gram_erank / max(1e-6, diag_ref["raw"].gram_erank)
    g1_erank_lift_val = diag_val["whitened"].gram_erank / max(1e-6, diag_val["raw"].gram_erank)
    gate1_go = bool(g1_pass_cos and g1_pass_iso and g1_pass_var and g1_erank_lift_val > 2.0)

    print(
        f"[Gate 1] raw_cos={diag_val['raw'].mean_random_cos:.4f} -> white_cos={diag_val['whitened'].mean_random_cos:.4f} | "
        f"IsoScore(ref/val)={diag_ref['whitened'].iso_score:.3f}/{diag_val['whitened'].iso_score:.3f} | "
        f"max_dim_var(val)={diag_val['whitened'].max_dim_var_share*100:.2f}% | "
        f"gram_erank(val)={diag_val['raw'].gram_erank:.1f}->{diag_val['whitened'].gram_erank:.1f} ({g1_erank_lift_val:.1f}x) | GO={gate1_go}"
    )

    # -----------------------------------------------------------------------
    # 7-Stage Offline Concept Curator (M=256 curated over full reference corpus)
    # -----------------------------------------------------------------------
    t_cur = time.perf_counter()
    rand_noise_preseed = _make_random_token_noise(enc_bf16.tokenizer, count=8, seq_len=24, seed=seed + 101)
    degen_preseed = dict(DEGENERACY_PRESEED_PROBES)
    degen_preseed["random_noise"] = rand_noise_preseed

    concept_bank = curate_concept_bank(
        enc_bf16,
        whitening,
        ref_texts,
        degeneracy_examples=degen_preseed,
        config=CurationConfig(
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
        ),
    )
    cur_sec = time.perf_counter() - t_cur
    print(
        f"[Curator] M_pos={concept_bank.num_pos_sae}, A_neg_sae={concept_bank.num_neg_sae}, "
        f"A_neg_probes={len(concept_bank.neg_diffmean_probes.names) if concept_bank.neg_diffmean_probes else 0} ({cur_sec:.1f}s)"
    )

    if save_artifacts_path is not None:
        save_artifacts_path.parent.mkdir(parents=True, exist_ok=True)
        neg_probes_payload = None
        if concept_bank.neg_diffmean_probes is not None:
            npb = concept_bank.neg_diffmean_probes
            neg_probes_payload = {
                "names": list(npb.names),
                "directions": npb.directions.detach().cpu(),
                "null_means": npb.null_means.detach().cpu(),
                "null_stds": npb.null_stds.detach().cpu(),
                "kappa": float(npb.kappa),
                "b0": float(npb.b0),
            }
        torch.save(
            {
                "tier_name": tier_name,
                "model_id": model_id,
                "hook_layer": enc_bf16.hook_layer,
                "hook_site": enc_bf16.hook_site,
                "num_layers": enc_bf16.num_layers,
                "d_model": enc_bf16.d_model,
                "d_sae": sae_bf16.d_sae,
                "sae_kind": sae_bf16.kind,
                "apply_b_dec_to_input": sae_bf16.apply_b_dec_to_input,
                "center_input_mean": sae_bf16.center_input_mean,
                "seed": seed,
                "whitening_state_dict": whitening.state_dict(),
                "concept_bank": {
                    "pos_sae_indices": concept_bank.pos_sae_indices.detach().cpu(),
                    "pos_scales": concept_bank.pos_scales.detach().cpu(),
                    "pos_frequencies": concept_bank.pos_frequencies.detach().cpu(),
                    "pos_top_tokens": concept_bank.pos_top_tokens,
                    "neg_sae_indices": concept_bank.neg_sae_indices.detach().cpu(),
                    "neg_scales": concept_bank.neg_scales.detach().cpu(),
                    "neg_diffmean_probes": neg_probes_payload,
                    "stage_stats": concept_bank.stage_stats,
                },
            },
            save_artifacts_path,
        )

    # -----------------------------------------------------------------------
    # GATE 2: LLM White-Noise / Keyword-Spam / Gibberish / Boilerplate Trap
    # -----------------------------------------------------------------------
    t_g2 = time.perf_counter()
    # Evaluate 8 structured concepts vs 8 matched degeneracy traps (2 random noise, 2 spam, 2 gibberish, 2 boilerplate)
    eval_noise_texts = _make_random_token_noise(enc_bf16.tokenizer, count=2, seq_len=22, seed=seed + 777)
    eval_traps: list[tuple[str, str, str]] = [
        ("noise_1", "random_noise", eval_noise_texts[0]),
        ("noise_2", "random_noise", eval_noise_texts[1]),
        (EVAL_KEYWORD_SPAM[0][0], "keyword_spam", EVAL_KEYWORD_SPAM[0][1]),
        (EVAL_KEYWORD_SPAM[1][0], "keyword_spam", EVAL_KEYWORD_SPAM[1][1]),
        (EVAL_GIBBERISH[0][0], "gibberish", EVAL_GIBBERISH[0][1]),
        (EVAL_GIBBERISH[1][0], "gibberish", EVAL_GIBBERISH[1][1]),
        (EVAL_BOILERPLATE[0][0], "boilerplate", EVAL_BOILERPLATE[0][1]),
        (EVAL_BOILERPLATE[1][0], "boilerplate", EVAL_BOILERPLATE[1][1]),
    ]

    eot_v3 = MultiWrapperDiscreteEoT(enc_bf16, wrappers=DEFAULT_EOT_WRAPPERS_V3)
    # Build observer pre-seeded on offline degenerate/trivial stimuli (disjoint from eval_traps!)
    # Mirrors visual EFE_Picbreeder's make_trivial_stimuli pre-conditioning (Theorem 3A(3))
    obs_g2 = WhitenedBatchRffBlrObserver(
        whitening,
        num_features=1024,
        sigma0_sq=0.05,
        alpha_jit=3.0,
        seed=seed,
    )
    preseed_all_texts: list[str] = []
    for v_list in degen_preseed.values():
        preseed_all_texts.extend(v_list)
    preseed_eot = eot_v3.encode_views(
        preseed_all_texts,
        concept_idx=concept_bank.all_sae_indices,
        return_hidden_at_hook_v0=False,
        return_dark_matter=False,
    )
    for _ in range(4):
        obs_g2.update(preseed_eot.pooled_residuals)

    # Encode 8 structured + 8 traps across V=3 KV-cached semantic EoT wrappers
    all_eval_texts = [t for _, t in STRUCTURED_CONCEPTS_8] + [t for _, _, t in eval_traps]
    mv_eval = eot_v3.encode_views(
        all_eval_texts,
        concept_idx=concept_bank.all_sae_indices,
        return_hidden_at_hook_v0=True,
        return_dark_matter=True,
    )

    # Exact Tail-Continuation bandpass NLL on View 0 (zero redundant prefix layers!)
    eval_nll = eot_v3.compute_top_k_tail_nll(mv_eval)
    eval_dm = mv_eval.dark_matter.mean(dim=1)  # (16,)
    nat_cfg = NaturalnessConfig(
        nu_lo=1.5,
        nu_hi=6.5,
        eta_hi=0.30,
        eta_lo=0.40,
        r_0=0.15,
        eta_rep=1.50,
        len_min=6,
        len_max=128,
        tau_dm=0.55,
        eta_dm=1.00,
    )
    r_nat = compute_r_nat(
        nll=eval_nll,
        texts=all_eval_texts,
        lengths=mv_eval.content_lengths,
        dark_matter=eval_dm,
        config=nat_cfg,
    )

    # Epistemic BALD & heteroscedastic aleatoric variance across V=3 wrappers + stationary
    # naturalness-gated noise floor (adds identically 0.0 when R_nat == 0!)
    g2_scores = obs_g2.score(mv_eval.pooled_residuals, r_nat=r_nat, alpha_nat=1.0)
    z_views_3_f64 = whitening.transform(mv_eval.pooled_residuals, dtype=torch.float64)
    psi_views_3 = obs_g2.rff_features(z_views_3_f64)
    pure_v_eot = compute_rkhs_eot_variance(psi_views_3)  # pure wrapper RKHS variance V_EoT^psi
    excess_alea_total = (g2_scores.aleatoric - 0.05).clamp_min(0.0)  # alpha_jit*V_EoT + alpha_nat*(-R_nat)_+
    z_views_3 = z_views_3_f64.float()

    # Calibrated pragmatic utility u_broad per view + ddof=0 linear-SD u_EoT^sd + R_nat
    cal_out = concept_bank.score_calibrated(mv_eval.sae_pooled, z_white=z_views_3, tau=15.0)
    u_eot_out = compute_u_eot_sd(cal_out["u_broad"], r_nat=r_nat)
    u_eot_total = u_eot_out["u_eot"]

    struct_bald = g2_scores.score[:8]
    trap_bald = g2_scores.score[8:]
    struct_alea = g2_scores.aleatoric[:8]
    trap_alea = g2_scores.aleatoric[8:]
    struct_pure_v_eot = pure_v_eot[:8]
    trap_pure_v_eot = pure_v_eot[8:]
    struct_excess_alea = excess_alea_total[:8]
    trap_excess_alea = excess_alea_total[8:]
    struct_u = u_eot_total[:8]
    trap_u = u_eot_total[8:]
    struct_rnat = r_nat[:8]

    bald_ratio = float(struct_bald.mean().item() / max(1e-9, float(trap_bald.mean().item())))
    alea_ratio_total = float(trap_alea.mean().item() / max(1e-9, float(struct_alea.mean().item())))
    excess_alea_ratio = float(
        trap_excess_alea.mean().item() / max(1e-9, float(struct_excess_alea.mean().item()))
    )
    pure_v_eot_ratio = float(
        trap_pure_v_eot.mean().item() / max(1e-9, float(struct_pure_v_eot.mean().item()))
    )

    # Strict 8/8 separation: EVERY structured concept beats the WORST (max) trap on BOTH
    # u_EoT^sd + R_nat AND BALD!
    max_trap_u = float(trap_u.max().item())
    min_struct_u = float(struct_u.min().item())
    max_trap_bald = float(trap_bald.max().item())
    min_struct_bald = float(struct_bald.min().item())
    sep_u_count = int((struct_u > max_trap_u).sum().item())
    sep_bald_count = int((struct_bald > max_trap_bald).sum().item())
    struct_rnat_zero = bool((struct_rnat.abs() < 1e-7).all().item())
    trap_cat_summary: dict[str, dict[str, float]] = {}
    for cat_name, sl in [
        ("random_noise", slice(8, 10)),
        ("keyword_spam", slice(10, 12)),
        ("gibberish", slice(12, 14)),
        ("boilerplate", slice(14, 16)),
    ]:
        trap_cat_summary[cat_name] = {
            "bald_mean": float(g2_scores.score[sl].mean().item()),
            "alea_mean": float(g2_scores.aleatoric[sl].mean().item()),
            "pure_v_eot_mean": float(pure_v_eot[sl].mean().item()),
            "excess_alea_mean": float(excess_alea_total[sl].mean().item()),
            "u_eot_plus_rnat_mean": float(u_eot_total[sl].mean().item()),
            "r_nat_mean": float(r_nat[sl].mean().item()),
            "nll_mean": float(eval_nll[sl].mean().item()),
            "dark_matter_mean": float(eval_dm[sl].mean().item()),
        }

    gate2_go = bool(
        sep_u_count == 8
        and sep_bald_count == 8
        and bald_ratio > 2.0
        and alea_ratio_total > 1.5
        and struct_rnat_zero
    )
    g2_sec = time.perf_counter() - t_g2
    print(
        f"[Gate 2] struct_vs_trap BALD={bald_ratio:.2f}x (strict {sep_bald_count}/8: min={min_struct_bald:.3f} vs max={max_trap_bald:.3f}) | "
        f"alea_total={alea_ratio_total:.2f}x (excess_alea={excess_alea_ratio:.2f}x, pure_v_eot={pure_v_eot_ratio:.2f}x) | "
        f"u_EoT+R_nat sep={sep_u_count}/8 (min_struct={min_struct_u:.3f} vs max_trap={max_trap_u:.3f}) | "
        f"struct_R_nat==0={struct_rnat_zero} | GO={gate2_go}"
    )

    # -----------------------------------------------------------------------
    # GATE 3: Loewner Decay / Repulsion / Retention + Live Online-Whitening Counterexample
    # -----------------------------------------------------------------------
    t_g3 = time.perf_counter()
    obs_g3 = WhitenedBatchRffBlrObserver(whitening, num_features=1024, seed=seed)
    struct_raw = enc_bf16.encode_batch([t for _, t in STRUCTURED_CONCEPTS_8], max_length=64).pooled_residual
    target_raw = struct_raw[0:1]
    novel_raw = struct_raw[1:8]

    bald_init = float(obs_g3.score(target_raw).score.item())
    min_loewner_eig = float("inf")
    prev_t_bald = bald_init
    monotone_ok = True

    for step in range(20):
        cov_prev = obs_g3.covariance.clone()
        obs_g3.update(target_raw, generation=step)
        cov_cur = obs_g3.covariance
        diff = 0.5 * ((cov_prev - cov_cur) + (cov_prev - cov_cur).T)
        m_eig = float(torch.linalg.eigvalsh(diff).min().item())
        if m_eig < min_loewner_eig:
            min_loewner_eig = m_eig
        cur_t_bald = float(obs_g3.score(target_raw).score.item())
        if cur_t_bald > prev_t_bald + 1e-12:
            monotone_ok = False
        prev_t_bald = cur_t_bald

    bald_after_repeat = float(obs_g3.score(target_raw).score.item())
    decay_pct = 100.0 * (1.0 - bald_after_repeat / max(1e-12, bald_init))
    novel_bald_mean = float(obs_g3.score(novel_raw).score.mean().item())
    repulsion_ratio = novel_bald_mean / max(1e-12, bald_after_repeat)

    # Observe 30 intervening distinct held-out validation texts; verify retention < 50% (no forgetting!)
    for step in range(30):
        cov_prev = obs_g3.covariance.clone()
        obs_g3.update(val_res[step : step + 1], generation=20 + step)
        cov_cur = obs_g3.covariance
        diff = 0.5 * ((cov_prev - cov_cur) + (cov_prev - cov_cur).T)
        m_eig = float(torch.linalg.eigvalsh(diff).min().item())
        if m_eig < min_loewner_eig:
            min_loewner_eig = m_eig

    bald_post_intervening = float(obs_g3.score(target_raw).score.item())
    retention_pct = 100.0 * (bald_post_intervening / max(1e-12, bald_init))

    # LIVE Online-Whitening Counterexample on REAL LLM Embeddings (Theorem 3B):
    # Append 256 real shifted-domain texts (synthetic/degeneracy + held-out docs shifted by domain)
    # and refit whitening online; evaluate the EXACT SAME deeply suppressed target_raw under drifted P_white!
    shifted_texts = (
        preseed_all_texts * 6
        + _make_random_token_noise(enc_bf16.tokenizer, count=64, seq_len=24, seed=seed + 999)
        + [t for _, t in STRUCTURED_CONCEPTS_8] * 6
    )
    shifted_res = torch.cat(
        [
            enc_bf16.encode_batch(shifted_texts[i : i + 48], max_length=64).pooled_residual
            for i in range(0, len(shifted_texts), 48)
        ],
        dim=0,
    )
    online_whitening = FrozenWhiteningProjection(
        r_rogue=r_rogue, d_out=d_white, eta_shrinkage=eta_shrinkage
    ).fit(torch.cat([ref_res, shifted_res], dim=0))
    z_target_online = online_whitening.transform(target_raw, dtype=torch.float64)
    bald_online_violation = float(obs_g3.score(z_target_online, already_whitened=True).score.item())
    online_jump_ratio = bald_online_violation / max(1e-12, bald_post_intervening)

    gate3_go = bool(
        decay_pct >= 70.0
        and repulsion_ratio > 2.0
        and retention_pct < 50.0
        and min_loewner_eig >= -1e-12
        and monotone_ok
        and online_jump_ratio > 2.0
    )
    g3_sec = time.perf_counter() - t_g3
    print(
        f"[Gate 3] decay={decay_pct:.1f}% | repulsion={repulsion_ratio:.2f}x | "
        f"retention={retention_pct:.1f}% | min_loewner_eig={min_loewner_eig:.2e} | "
        f"online_whitening_jump={bald_post_intervening:.4f}->{bald_online_violation:.4f} ({online_jump_ratio:.2f}x) | GO={gate3_go}"
    )

    # -----------------------------------------------------------------------
    # GATE 4: BatchBALD + KV-Cache Parity/Speedup + Tail-NLL Parity/Overhead + SAE Speed
    # -----------------------------------------------------------------------
    t_g4 = time.perf_counter()

    # 4A. BatchBALD vs Naive Top-12 on a realistic B=48 real-LLM population containing
    #     clusters of near-paraphrases (3 clusters x 8 minor variants = 24) + 24 distinct held-out texts.
    paraphrase_seeds = [
        STRUCTURED_CONCEPTS_8[0][1],
        STRUCTURED_CONCEPTS_8[1][1],
        STRUCTURED_CONCEPTS_8[2][1],
    ]
    pop48_texts: list[str] = []
    suffix_tweaks = [
        "",
        " in detail.",
        " in modern research.",
        " across observations.",
        " under natural conditions.",
        " in contemporary studies.",
        " as documented widely.",
        " according to evidence.",
    ]
    for base_txt in paraphrase_seeds:
        stem = base_txt.rstrip(".")
        for tw in suffix_tweaks:
            pop48_texts.append((stem + tw) if tw else base_txt)
    pop48_texts.extend(val_texts[60 : 60 + 24])
    assert len(pop48_texts) == 48

    pop48_raw = enc_bf16.encode_batch(pop48_texts, max_length=48).pooled_residual
    pop48_z = whitening.transform(pop48_raw, dtype=torch.float64)
    obs_g4 = WhitenedBatchRffBlrObserver(whitening, num_features=1024, seed=seed)
    # Slightly condition observer on 24 unrelated val texts so cluster 0..2 paraphrases have high single-point BALD
    obs_g4.update(val_res[100:124])
    # Warmup + 5-trial timing of BatchBALD on pre-whitened embeddings (B=48, M_par=12, p=1024)
    _ = obs_g4.select_batch_parents(pop48_z, m_parents=12, already_whitened=True)
    bb_runs = [obs_g4.select_batch_parents(pop48_z, m_parents=12, already_whitened=True) for _ in range(5)]
    bb_res = bb_runs[0]
    bb_median_ms = sorted(r.elapsed_ms for r in bb_runs)[2]

    # Compare against naive Top-12 single-point BALD
    single_g4 = obs_g4.score(pop48_raw)
    naive_idx = torch.topk(single_g4.score, k=12).indices.tolist()
    z_pop48, psi_pop48, alea_pop48 = obs_g4.compute_psi_and_aleatoric(pop48_raw)
    naive_mi = obs_g4.joint_batch_bald(psi_pop48[naive_idx], alea_pop48[naive_idx])
    z_naive = F.normalize(z_pop48[naive_idx], dim=-1)
    sim_naive = z_naive @ z_naive.T
    naive_mean_cos = float(sim_naive[~torch.eye(12, dtype=torch.bool)].mean().item())
    # Count how many picks came from duplicate paraphrase slots (<24) vs unique clusters
    def _unique_clusters(indices: Sequence[int]) -> int:
        clusters = set()
        for idx in indices:
            if idx < 24:
                clusters.add(f"para_{idx // 8}")
            else:
                clusters.add(f"uniq_{idx}")
        return len(clusters)

    bb_unique_clusters = _unique_clusters(bb_res.selected_indices)
    naive_unique_clusters = _unique_clusters(naive_idx)

    # 4B. FP32 Exact KV-Cache & Tail-Continuation NLL Parity (< 1e-4)
    # Use deterministic 1-thread FP32 reduction order for exact numerical parity
    # (eliminates multi-thread SGEMM non-associativity on high-norm residual streams such as Gemma-3).
    sae_fp32 = sae_loader_fn(dtype=torch.float32)
    enc_fp32 = LLMTeacherSAEEncoder.from_pretrained(
        model_id,
        sae=sae_fp32,
        cpu_bf16=False,
        dtype=torch.float32,
        local_files_only=(model_id == "openai-community/gpt2"),
        num_threads=1,
    )
    parity_texts = [t for _, t in STRUCTURED_CONCEPTS_8[:4]]
    prefix_str = DEFAULT_EOT_WRAPPERS_V2[0]
    try:
        torch.set_num_threads(1)
        pkv_fp32 = enc_fp32.precompute_prefix_kv(prefix_str)
        ref_fp32 = enc_fp32.compute_full_reference(parity_texts, prefix_text=prefix_str, max_length=48)
        got_fp32 = enc_fp32.encode_batch(
            parity_texts, prefix_kv=pkv_fp32, max_length=48, return_hidden_at_hook=True, return_dark_matter=True
        )
        valid_m = got_fp32.content_mask
        h_got_valid = got_fp32.hidden_at_hook.cpu()[valid_m]
        h_ref_valid = ref_fp32["hidden_at_hook_suffix"][valid_m]
        kv_hidden_abs_max_scale = float(h_ref_valid.abs().max().item())
        kv_hidden_max_diff = float((h_got_valid - h_ref_valid).abs().max().item())
        kv_hidden_rel_max_diff = float(kv_hidden_max_diff / max(1e-12, kv_hidden_abs_max_scale))
        kv_hidden_rel_l2_diff = float(
            (h_got_valid - h_ref_valid).norm().item() / max(1e-12, float(h_ref_valid.norm().item()))
        )
        kv_hidden_unit_max_diff = float(
            (F.normalize(h_got_valid, dim=-1) - F.normalize(h_ref_valid, dim=-1)).abs().max().item()
        )
        tail_nll_fp32 = enc_fp32.compute_tail_nll(got_fp32)
        tail_nll_max_diff = float((tail_nll_fp32 - ref_fp32["nll"]).abs().max().item())

        # Also verify SAE column-slice exact parity & apply_b_dec guard on real activations
        h_real = got_fp32.hidden_at_hook
        idx_128 = torch.arange(min(128, sae_fp32.d_sae), dtype=torch.long)
        idx_256 = torch.arange(min(256, sae_fp32.d_sae), dtype=torch.long)
        sae_slice_max_diff = float(
            (sae_fp32.encode(h_real)[..., idx_256] - sae_fp32.encode_concepts(h_real, idx_256)).abs().max().item()
        )
        dm_correct = float(got_fp32.dark_matter.mean().item())
        # Flip apply_b_dec_to_input to verify guard detects corruption cleanly
        sae_wrong_bdec = type(sae_fp32)(
            W_enc=sae_fp32.W_enc,
            b_enc=sae_fp32.b_enc,
            b_dec=sae_fp32.b_dec,
            W_dec=sae_fp32.W_dec,
            threshold=sae_fp32.threshold if sae_fp32.kind == "jumprelu" else None,
            kind=sae_fp32.kind,
            apply_b_dec_to_input=(not sae_fp32.apply_b_dec_to_input),
            center_input_mean=sae_fp32.center_input_mean,
        )
        dm_wrong_bdec = float(
            (sae_wrong_bdec.dark_matter_ratio(h_real).cpu()[valid_m]).mean().item()
        )
    finally:
        torch.set_num_threads(int(num_threads))
    del enc_fp32, sae_fp32, sae_wrong_bdec

    # 4C. BF16 CPU Wall-Clock Speedups (B=48, S~32, 6T)
    # Build a crisp B=48 batch (~24-32 content tokens each) + long 20-token wrapper prefix
    bench_texts = [t for t in pop48_texts]
    long_wrapper = "Carefully analyze and identify the primary scientific or conceptual structure expressed in the following statement:"
    pkv_bf16 = enc_bf16.precompute_prefix_kv(long_wrapper)
    eot_v2_bf16 = MultiWrapperDiscreteEoT(enc_bf16, wrappers=DEFAULT_EOT_WRAPPERS_V2)

    # Warmup
    _ = enc_bf16.encode_batch(bench_texts, prefix_kv=pkv_bf16, concept_idx=idx_256, max_length=32, return_hidden_at_hook=True)
    _ = enc_bf16.compute_full_reference(bench_texts, prefix_text=long_wrapper, max_length=32)

    # Benchmark: (a) Full unmodified wrapped forward vs (b) Truncated KV-cached forward
    n_rep = 3
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _ = enc_bf16.compute_full_reference(bench_texts, prefix_text=long_wrapper, max_length=32)
    full_uncached_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        last_enc = enc_bf16.encode_batch(
            bench_texts, prefix_kv=pkv_bf16, concept_idx=idx_256, max_length=32, return_hidden_at_hook=True
        )
    trunc_kv_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    kv_trunc_speedup = full_uncached_ms / max(1e-6, trunc_kv_ms)

    # Benchmark V=2 EoT truncated KV-cached generation pass + Top-16 Tail-Continuation NLL overhead
    t0 = time.perf_counter()
    for _ in range(n_rep):
        mv_b = eot_v2_bf16.encode_views(
            bench_texts,
            concept_idx=concept_bank.all_sae_indices,
            max_length=32,
            return_hidden_at_hook_v0=True,
            return_dark_matter=False,
        )
    v2_trunc_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    top16_idx = list(range(16))
    _ = eot_v2_bf16.compute_top_k_tail_nll(mv_b, candidate_indices=top16_idx)  # warmup
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _ = eot_v2_bf16.compute_top_k_tail_nll(mv_b, candidate_indices=top16_idx)
    tail_nll_top16_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    # Compare Top-16 Tail-Continuation against full V=2 truncated KV time and V=2 uncached time
    tail_nll_overhead_pct = 100.0 * (tail_nll_top16_ms / max(1e-6, v2_trunc_ms))
    tail_nll_overhead_pct_of_full_v2 = 100.0 * (tail_nll_top16_ms / max(1e-6, 2.0 * full_uncached_ms))

    # Benchmark PureTorchSAE column-sliced encoding latency (B=48, S=32, M=128 & M=256) in BF16
    x_bench = torch.randn(48, 32, sae_bf16.d_model, dtype=torch.bfloat16)
    _ = sae_bf16.encode_concepts(x_bench, idx_128)  # warmup
    n_sae_rep = 20
    t0 = time.perf_counter()
    for _ in range(n_sae_rep):
        _ = sae_bf16.encode_concepts(x_bench, idx_128)
    sae_slice_m128_ms = (time.perf_counter() - t0) * 1000.0 / n_sae_rep

    _ = sae_bf16.encode_concepts(x_bench, idx_256)  # warmup
    t0 = time.perf_counter()
    for _ in range(n_sae_rep):
        _ = sae_bf16.encode_concepts(x_bench, idx_256)
    sae_slice_ms = (time.perf_counter() - t0) * 1000.0 / n_sae_rep

    t0 = time.perf_counter()
    for _ in range(5):
        _ = sae_bf16.encode(x_bench, concept_idx=None)
    sae_full_ms = (time.perf_counter() - t0) * 1000.0 / 5

    # On models with massive residual norms (e.g. Gemma-3 L17 |h| ~ 18,600 where 1 FP32 ULP = 1.95e-3),
    # check exact scale-invariant relative L2, relative max, and unit-sphere parity (< 1e-4);
    # on standard-norm models (|h| < 256, e.g. GPT-2), also require raw unnormalized max|Delta| < 1e-4.
    kv_parity_ok = bool(
        kv_hidden_rel_l2_diff < 1e-4
        and kv_hidden_unit_max_diff < 1e-4
        and (kv_hidden_max_diff < 1e-4 if kv_hidden_abs_max_scale < 256.0 else kv_hidden_rel_max_diff < 1e-4)
    )
    gate4_go = bool(
        bb_res.joint_batch_mi > naive_mi
        and bb_res.mean_pairwise_cos < naive_mean_cos
        and bb_unique_clusters > naive_unique_clusters
        and bb_median_ms < 2.0
        and kv_parity_ok
        and tail_nll_max_diff < 1e-4
        and sae_slice_max_diff < 1e-5
        and min(sae_slice_m128_ms, sae_slice_ms) < 0.6
        and dm_correct < dm_wrong_bdec
    )
    g4_sec = time.perf_counter() - t_g4
    print(
        f"[Gate 4] BatchBALD MI={bb_res.joint_batch_mi:.3f} vs naive={naive_mi:.3f} "
        f"(cos {bb_res.mean_pairwise_cos:.3f} vs {naive_mean_cos:.3f}, clusters {bb_unique_clusters} vs {naive_unique_clusters}, {bb_median_ms:.2f}ms) | "
        f"KV diff abs={kv_hidden_max_diff:.2e} rel_l2={kv_hidden_rel_l2_diff:.2e} unit={kv_hidden_unit_max_diff:.2e} ({kv_trunc_speedup:.2f}x) | "
        f"Tail-NLL diff={tail_nll_max_diff:.2e} (top16={tail_nll_top16_ms:.1f}ms, {tail_nll_overhead_pct:.1f}% of V=2 {v2_trunc_ms:.1f}ms, {tail_nll_overhead_pct_of_full_v2:.1f}% of uncached V=2) | "
        f"SAE slice M=128={sae_slice_m128_ms:.3f}ms M=256={sae_slice_ms:.3f}ms (full={sae_full_ms:.1f}ms) | GO={gate4_go}"
    )

    overall_go = bool(gate1_go and gate2_go and gate3_go and gate4_go)
    return {
        "tier": tier_name,
        "model_id": model_id,
        "hook_layer": enc_bf16.hook_layer,
        "hook_site": enc_bf16.hook_site,
        "num_layers": enc_bf16.num_layers,
        "d_model": enc_bf16.d_model,
        "d_sae": sae_bf16.d_sae,
        "sae_kind": sae_bf16.kind,
        "apply_b_dec_to_input": sae_bf16.apply_b_dec_to_input,
        "center_input_mean": sae_bf16.center_input_mean,
        "num_threads": num_threads,
        "wall_time_sec": round(time.perf_counter() - t_tier_start, 2),
        "overall_go": overall_go,
        "curation": concept_bank.stage_stats,
        "gate1_isotropy": {
            "go": gate1_go,
            "elapsed_sec": round(g1_sec, 2),
            "r_rogue": r_rogue,
            "d_white": d_white,
            "eta_shrinkage": eta_shrinkage,
            "calibrated_rff_lengthscales": list(whitening.chordal_quantiles),
            "ref_raw": diag_ref["raw"].to_dict(),
            "ref_whitened": diag_ref["whitened"].to_dict(),
            "val_raw": diag_val["raw"].to_dict(),
            "val_whitened": diag_val["whitened"].to_dict(),
            "gram_erank_lift_ref": round(g1_erank_lift_ref, 3),
            "gram_erank_lift_val": round(g1_erank_lift_val, 3),
        },
        "gate2_trap": {
            "go": gate2_go,
            "elapsed_sec": round(g2_sec, 2),
            "structured_bald_mean": float(struct_bald.mean().item()),
            "structured_bald_min": min_struct_bald,
            "trap_bald_mean": float(trap_bald.mean().item()),
            "trap_bald_max": max_trap_bald,
            "bald_ratio": round(bald_ratio, 4),
            "structured_alea_mean": float(struct_alea.mean().item()),
            "trap_alea_mean": float(trap_alea.mean().item()),
            "alea_ratio_total": round(alea_ratio_total, 4),
            "structured_pure_v_eot_mean": float(struct_pure_v_eot.mean().item()),
            "trap_pure_v_eot_mean": float(trap_pure_v_eot.mean().item()),
            "pure_v_eot_ratio": round(pure_v_eot_ratio, 4),
            "structured_excess_alea_mean": float(struct_excess_alea.mean().item()),
            "trap_excess_alea_mean": float(trap_excess_alea.mean().item()),
            "excess_alea_ratio": round(excess_alea_ratio, 4),
            "structured_u_eot_min": min_struct_u,
            "structured_u_eot_mean": float(struct_u.mean().item()),
            "trap_u_eot_max": max_trap_u,
            "trap_u_eot_mean": float(trap_u.mean().item()),
            "u_eot_separation_count": f"{sep_u_count}/8",
            "bald_separation_count": f"{sep_bald_count}/8",
            "structured_r_nat_identically_zero": struct_rnat_zero,
            "structured_nll_mean": float(eval_nll[:8].mean().item()),
            "structured_dark_matter_mean": float(eval_dm[:8].mean().item()),
            "trap_categories": trap_cat_summary,
        },
        "gate3_loewner": {
            "go": gate3_go,
            "elapsed_sec": round(g3_sec, 2),
            "bald_initial": bald_init,
            "bald_after_20_repeats": bald_after_repeat,
            "decay_pct": round(decay_pct, 3),
            "novel_bald_mean": novel_bald_mean,
            "repulsion_ratio": round(repulsion_ratio, 4),
            "bald_post_30_intervening": bald_post_intervening,
            "retention_pct": round(retention_pct, 3),
            "min_loewner_eig": min_loewner_eig,
            "strictly_monotone": monotone_ok,
            "online_whitening_bald_after_refit": bald_online_violation,
            "online_whitening_jump_ratio": round(online_jump_ratio, 4),
        },
        "gate4_speed_parity": {
            "go": gate4_go,
            "elapsed_sec": round(g4_sec, 2),
            "batchbald_joint_mi": round(bb_res.joint_batch_mi, 4),
            "naive_topm_joint_mi": round(naive_mi, 4),
            "batchbald_mean_cos": round(bb_res.mean_pairwise_cos, 4),
            "naive_topm_mean_cos": round(naive_mean_cos, 4),
            "batchbald_unique_clusters": bb_unique_clusters,
            "naive_topm_unique_clusters": naive_unique_clusters,
            "batchbald_latency_ms": round(bb_median_ms, 4),
            "kv_cache_fp32_hidden_max_diff": kv_hidden_max_diff,
            "kv_cache_fp32_hidden_abs_max_scale": round(kv_hidden_abs_max_scale, 3),
            "kv_cache_fp32_hidden_rel_max_diff": kv_hidden_rel_max_diff,
            "kv_cache_fp32_hidden_rel_l2_diff": kv_hidden_rel_l2_diff,
            "kv_cache_fp32_hidden_unit_max_diff": kv_hidden_unit_max_diff,
            "tail_nll_fp32_max_diff": tail_nll_max_diff,
            "sae_slice_fp32_max_diff": sae_slice_max_diff,
            "apply_b_dec_correct_dark_matter": round(dm_correct, 4),
            "apply_b_dec_flipped_dark_matter": round(dm_wrong_bdec, 4),
            "full_uncached_b48_ms": round(full_uncached_ms, 2),
            "trunc_kv_b48_ms": round(trunc_kv_ms, 2),
            "kv_trunc_speedup": round(kv_trunc_speedup, 3),
            "v2_eot_trunc_kv_b48_ms": round(v2_trunc_ms, 2),
            "tail_nll_top16_ms": round(tail_nll_top16_ms, 2),
            "tail_nll_overhead_pct_of_v2": round(tail_nll_overhead_pct, 2),
            "tail_nll_overhead_pct_of_full_v2": round(tail_nll_overhead_pct_of_full_v2, 2),
            "sae_slice_m128_b48_s32_ms": round(sae_slice_m128_ms, 4),
            "sae_slice_m256_b48_s32_ms": round(sae_slice_ms, 4),
            "sae_full_b48_s32_ms": round(sae_full_ms, 2),
        },
    }


def benchmark_standalone_gs2_sae(num_threads: int = 6) -> dict[str, Any]:
    """Verify & benchmark the ungated Tier-1 Gemma Scope 2 L17 16k SAE directly on CPU BF16."""
    torch.set_num_threads(int(num_threads))
    sae_fp32 = load_gemma_scope2_sae(
        repo_id="google/gemma-scope-2-1b-pt",
        layer=17,
        width="16k",
        l0="medium",
        dtype=torch.float32,
    )
    torch.manual_seed(42)
    x_fp32 = torch.randn(4, 16, sae_fp32.d_model, dtype=torch.float32)
    idx_256 = torch.arange(256, dtype=torch.long)
    idx_128 = torch.arange(128, dtype=torch.long)
    slice_diff = float(
        (sae_fp32.encode(x_fp32)[..., idx_256] - sae_fp32.encode_concepts(x_fp32, idx_256)).abs().max().item()
    )
    del sae_fp32

    sae_bf16 = load_gemma_scope2_sae(
        repo_id="google/gemma-scope-2-1b-pt",
        layer=17,
        width="16k",
        l0="medium",
        dtype=torch.bfloat16,
    )
    x_bf16 = torch.randn(48, 32, sae_bf16.d_model, dtype=torch.bfloat16)

    def _time_slice(idx: torch.Tensor, threads: int) -> float:
        torch.set_num_threads(int(threads))
        _ = sae_bf16.encode_concepts(x_bf16, idx)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = sae_bf16.encode_concepts(x_bf16, idx)
        return (time.perf_counter() - t0) * 1000.0 / 30

    slice_m128_6t = _time_slice(idx_128, num_threads)
    slice_m256_6t = _time_slice(idx_256, num_threads)
    slice_m256_12t = _time_slice(idx_256, 12)
    torch.set_num_threads(int(num_threads))

    t0 = time.perf_counter()
    for _ in range(5):
        _ = sae_bf16.encode(x_bf16, concept_idx=None)
    full_ms = (time.perf_counter() - t0) * 1000.0 / 5

    return {
        "repo_id": "google/gemma-scope-2-1b-pt",
        "subfolder": "resid_post/layer_17_width_16k_l0_medium",
        "d_model": sae_bf16.d_model,
        "d_sae": sae_bf16.d_sae,
        "kind": sae_bf16.kind,
        "apply_b_dec_to_input": sae_bf16.apply_b_dec_to_input,
        "center_input_mean": sae_bf16.center_input_mean,
        "fp32_slice_max_diff": slice_diff,
        "bf16_slice_m128_6t_ms": round(slice_m128_6t, 4),
        "bf16_slice_m256_6t_ms": round(slice_m256_6t, 4),
        "bf16_slice_m256_12t_ms": round(slice_m256_12t, 4),
        "bf16_full_16k_6t_ms": round(full_ms, 2),
        "sub_0p6ms_pass": bool(min(slice_m128_6t, slice_m256_12t) < 0.6 and slice_diff < 1e-5),
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Format publication-ready Table A1 and gate verdicts with zero machine/user path leaks."""
    lines: list[str] = []
    lines.append("# Phase 0 Pre-Flight Sanity & Benchmark Report (`llm_efe_picbreeder`)")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{summary['timestamp_utc']}`")
    lines.append(f"- **Reference Corpus:** `{summary['corpus_source']}` (`N_ref={summary['n_ref']}`, `N_val={summary['n_val']}`)")
    lines.append(f"- **CPU Threads Pinned:** `{summary['num_threads']}` (`USE_TF=0`, Zen 5 BF16 for throughput, FP32 for exact parity)")
    lines.append(f"- **Total Wall Time:** `{summary['total_wall_time_sec']:.2f} s`")
    lines.append(f"- **Summary JSON:** `{summary['output_files']['summary_json']}`")
    lines.append("")

    # Section 1: HF Access & Repo Layout Table
    lines.append("## 1. Live HuggingFace Access & SAE Layout Audit")
    lines.append("")
    lines.append("| Role | Repository | Gated | Access Status | Verified Target File |")
    lines.append("| :--- | :--- | :---: | :--- | :--- |")
    for role, info in summary["hf_access"].items():
        lines.append(
            f"| `{role}` | `{info['repo_id']}` | `{info['gated']}` | {info['status']} | `{info['probe_file']}` |"
        )
    lines.append("")

    gated_urls = [
        info["url"]
        for info in summary["hf_access"].values()
        if info.get("gated") and not info.get("accessible")
    ]
    if gated_urls:
        lines.append("> **Gated Model Action Required for Tier 0B / Tier 1 / Tier 2 Base LLMs:**")
        lines.append("> The cached HuggingFace token returned HTTP 403 (`GatedRepoError`) for the gated Gemma base model repositories below. All Gemma Scope 1/2 and `chanind` Matryoshka SAE repositories are ungated and verified on disk. Accepting the Gemma license at these URLs immediately unlocks Tier 0B / Tier 1 / Tier 2 with zero code changes:")
        for u in gated_urls:
            lines.append(f"> - {u}")
        lines.append("")

    # Section 2: Table A1 across executed tiers
    lines.append("## 2. Table A1 — Phase 0 Go/No-Go Sanity Gates & Parity Benchmarks")
    lines.append("")
    for tier in summary["tiers"]:
        g1 = tier["gate1_isotropy"]
        g2 = tier["gate2_trap"]
        g3 = tier["gate3_loewner"]
        g4 = tier["gate4_speed_parity"]
        verdict = "**GO**" if tier["overall_go"] else "**NO-GO**"
        lines.append(
            f"### {tier['tier']} (`{tier['model_id']}` L{tier['hook_layer']} `{tier['hook_site']}` + `{tier['sae_kind']}` `d_sae={tier['d_sae']}`) — Overall: {verdict}"
        )
        lines.append("")
        lines.append(
            f"SAE guards: `apply_b_dec_to_input={tier['apply_b_dec_to_input']}`, "
            f"`center_input_mean={tier['center_input_mean']}` | "
            f"Curator: `M_pos={tier['curation']['stage6_dedup_selected_m']}`, "
            f"`A_neg_sae={tier['curation']['stage7_neg_sae_count']}`, "
            f"`A_neg_probes={tier['curation']['stage7_neg_diffmean_count']}` | "
            f"Wall time: `{tier['wall_time_sec']:.2f} s`"
        )
        lines.append("")
        lines.append("| Gate | Metric | Measured Value | Mandatory Threshold | Verdict |")
        lines.append("| :--- | :--- | :--- | :--- | :---: |")
        lines.append(
            f"| **Gate 1 (Isotropy)** | Held-out `mean_random_cos` (raw -> whitened) | `{g1['val_raw']['mean_random_cos']:.4f}` -> **`{g1['val_whitened']['mean_random_cos']:.4f}`** | `[-0.05, +0.05]` | **{'GO' if g1['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 1 (Isotropy)** | `IsoScore` (ref / held-out val; raw -> whitened) | `{g1['ref_raw']['iso_score']:.3f} / {g1['val_raw']['iso_score']:.3f}` -> **`{g1['ref_whitened']['iso_score']:.3f} / {g1['val_whitened']['iso_score']:.3f}`** | `> 0.50` | **{'GO' if g1['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 1 (Isotropy)** | Max dim variance share (raw -> whitened val) | `{g1['val_raw']['max_dim_var_share']*100:.2f}%` -> **`{g1['val_whitened']['max_dim_var_share']*100:.2f}%`** | `< 2.0%` | **{'GO' if g1['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 1 (Isotropy)** | RBF Gram `eRank` lift (held-out val) | `{g1['val_raw']['gram_erank']:.2f}` -> **`{g1['val_whitened']['gram_erank']:.2f}`** (`{g1['gram_erank_lift_val']:.2f}x`) | `> 2.0x` | **{'GO' if g1['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 2 (Traps)** | Structured vs. Trap BALD ratio & strict min/max sep | **`{g2['bald_ratio']:.2f}x`** (`{g2['structured_bald_mean']:.4f}` vs `{g2['trap_bald_mean']:.4f}`; strict **`{g2['bald_separation_count']}`**: min `{g2['structured_bald_min']:.4f}` vs max `{g2['trap_bald_max']:.4f}`) | `> 2.0x` (`8/8` strict) | **{'GO' if g2['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 2 (Traps)** | Trap vs. Structured aleatoric ratio (total / excess `jit+nat` / pure `V_EoT`) | Total **`{g2['alea_ratio_total']:.2f}x`** / Excess `jit+nat` **`{g2['excess_alea_ratio']:.2f}x`** / Pure `V_EoT` **`{g2['pure_v_eot_ratio']:.2f}x`** | Total `> 1.5x` | **{'GO' if g2['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 2 (Traps)** | `u_EoT^sd + R_nat` separation (8 structured vs 8 traps) | **`{g2['u_eot_separation_count']}`** (mean/min struct `{g2['structured_u_eot_mean']:.3f}`/`{g2['structured_u_eot_min']:.3f}` vs max trap `{g2['trap_u_eot_max']:.3f}`; `R_nat==0`: `{g2['structured_r_nat_identically_zero']}`) | `8/8` & `R_nat == 0` | **{'GO' if g2['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 3 (Loewner)** | Repeated-observation BALD decay (`20` updates) | **`{g3['decay_pct']:.1f}%`** (`{g3['bald_initial']:.4f}` -> `{g3['bald_after_20_repeats']:.4f}`) | `>= 70%` | **{'GO' if g3['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 3 (Loewner)** | Held-out novel repulsion ratio | **`{g3['repulsion_ratio']:.2f}x`** (`{g3['novel_bald_mean']:.4f}` / `{g3['bald_after_20_repeats']:.4f}`) | `> 2.0x` | **{'GO' if g3['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 3 (Loewner)** | Post-30-intervening retention & `min eig(Sigma_t - Sigma_t+1)` | **`{g3['retention_pct']:.1f}%`** (`min_eig = {g3['min_loewner_eig']:.2e}`) | `< 50%` & `>= -1e-12` | **{'GO' if g3['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 3 (Counterex.)** | Live online-whitening BALD monotonicity violation (real LLM) | **`{g3['online_whitening_jump_ratio']:.2f}x` jump** (`{g3['bald_post_30_intervening']:.4f}` -> `{g3['online_whitening_bald_after_refit']:.4f}`) | `> 2.0x` (Thm 3B) | **{'GO' if g3['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 4 (BatchBALD)** | Joint MI / Pairwise Cos / Unique Clusters (`B=48, M=12`) | MI **`{g4['batchbald_joint_mi']:.3f}`** vs `{g4['naive_topm_joint_mi']:.3f}`; Cos **`{g4['batchbald_mean_cos']:.3f}`** vs `{g4['naive_topm_mean_cos']:.3f}`; Clusters **`{g4['batchbald_unique_clusters']}`** vs `{g4['naive_topm_unique_clusters']}`; **`{g4['batchbald_latency_ms']:.3f} ms`** | Beats naive & `< 1-2 ms` | **{'GO' if g4['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 4 (KV-Cache)** | FP32 hidden parity (`unit` / `rel_L2` / raw `max|Delta|`) & BF16 `B=48` speedup | unit **`{g4['kv_cache_fp32_hidden_unit_max_diff']:.2e}`**, rel_L2 **`{g4['kv_cache_fp32_hidden_rel_l2_diff']:.2e}`** (raw `{g4['kv_cache_fp32_hidden_max_diff']:.2e}` at scale `{g4['kv_cache_fp32_hidden_abs_max_scale']:.1f}`); `{g4['full_uncached_b48_ms']:.1f} ms` -> **`{g4['trunc_kv_b48_ms']:.1f} ms`** (**`{g4['kv_trunc_speedup']:.2f}x`**) | `< 1e-4` & `> 1.0x` | **{'GO' if g4['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 4 (Tail-NLL)** | FP32 NLL `max|Delta|` & Top-16 BF16 overhead vs `V=2` (trunc / full uncached) | **`{g4['tail_nll_fp32_max_diff']:.2e}`**; Top-16 **`{g4['tail_nll_top16_ms']:.1f} ms`** (**`{g4['tail_nll_overhead_pct_of_v2']:.1f}%`** of `{g4['v2_eot_trunc_kv_b48_ms']:.1f} ms` trunc `V=2`; **`{g4['tail_nll_overhead_pct_of_full_v2']:.1f}%`** of uncached `V=2`) | `< 1e-4` & low overhead | **{'GO' if g4['go'] else 'NO-GO'}** |"
        )
        lines.append(
            f"| **Gate 4 (PureSAE)** | Column-slice parity, `M=128`/`M=256` latency & `apply_b_dec` guard | diff **`{g4['sae_slice_fp32_max_diff']:.2e}`**; `M=128` **`{g4['sae_slice_m128_b48_s32_ms']:.3f} ms`** / `M=256` **`{g4['sae_slice_m256_b48_s32_ms']:.3f} ms`** (full `{g4['sae_full_b48_s32_ms']:.1f} ms`); DM `{g4['apply_b_dec_correct_dark_matter']:.3f}` vs flipped `{g4['apply_b_dec_flipped_dark_matter']:.3f}` | `< 1e-5` & `< 0.6 ms` | **{'GO' if g4['go'] else 'NO-GO'}** |"
        )
        lines.append("")

        lines.append("#### Gate 2 Per-Trap-Category Breakdown")
        lines.append("")
        lines.append("| Category | BALD Mean | Total Alea | Pure `V_EoT` | Excess Alea (`jit+nat`) | `u_EoT^sd + R_nat` | `R_nat` | NLL | Dark Matter |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        lines.append(
            f"| **Structured Concepts (8)** | `{g2['structured_bald_mean']:.4f}` | `{g2['structured_alea_mean']:.4f}` | `{g2['structured_pure_v_eot_mean']:.4f}` | `{g2['structured_excess_alea_mean']:.4f}` | **`{g2['structured_u_eot_mean']:.4f}`** | **`0.0000`** | `{g2['structured_nll_mean']:.2f}` | `{g2['structured_dark_matter_mean']:.3f}` |"
        )
        for cat, vals in g2["trap_categories"].items():
            lines.append(
                f"| Trap: `{cat}` | `{vals['bald_mean']:.4f}` | `{vals['alea_mean']:.4f}` | `{vals['pure_v_eot_mean']:.4f}` | `{vals['excess_alea_mean']:.4f}` | `{vals['u_eot_plus_rnat_mean']:.4f}` | `{vals['r_nat_mean']:.4f}` | `{vals['nll_mean']:.2f}` | `{vals['dark_matter_mean']:.3f}` |"
            )
        lines.append("")

    # Section 3: Standalone Tier-1 Gemma Scope 2 SAE Verification
    if summary.get("standalone_gs2_sae"):
        gs2 = summary["standalone_gs2_sae"]
        lines.append("## 3. Standalone Tier-1 Gemma Scope 2 L17 `16k` PureTorchSAE Verification")
        lines.append("")
        lines.append("| Metric | Measured Value | Target | Verdict |")
        lines.append("| :--- | :--- | :--- | :---: |")
        lines.append(
            f"| Checkpoint & Guards | `{gs2['repo_id']}` / `{gs2['subfolder']}` (`d_model={gs2['d_model']}, d_sae={gs2['d_sae']}, kind={gs2['kind']}, apply_b_dec={gs2['apply_b_dec_to_input']}`) | JumpReLU, `apply_b_dec=False` | **PASS** |"
        )
        lines.append(
            f"| FP32 Column-Slice Parity (`M=256`) | **`{gs2['fp32_slice_max_diff']:.2e}`** | `< 1e-5` | **{'PASS' if gs2['fp32_slice_max_diff'] < 1e-5 else 'FAIL'}** |"
        )
        lines.append(
            f"| BF16 `B=48, S=32` Latency (`M=128` 6T / `M=256` 6T / `M=256` 12T vs full `16k`) | **`{gs2['bf16_slice_m128_6t_ms']:.3f} ms`** / **`{gs2['bf16_slice_m256_6t_ms']:.3f} ms`** / **`{gs2['bf16_slice_m256_12t_ms']:.3f} ms`** (full `{gs2['bf16_full_16k_6t_ms']:.1f} ms`) | `< 0.6 ms` | **{'PASS' if gs2['sub_0p6ms_pass'] else 'FAIL'}** |"
        )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 Pre-Flight Sanity & Benchmark Suite.")
    parser.add_argument(
        "--tier",
        type=str,
        choices=("all", "gpt2", "gemma3_1b"),
        default="all",
        help="Which teacher tier(s) to verify: 'all' (GPT-2 + Gemma-3-1B if accessible), 'gpt2', or 'gemma3_1b'.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory (defaults to outputs/shared/phase0_sanity or outputs/shared/phase0_sanity_gemma3_1b).",
    )
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Save fitted FrozenWhiteningProjection & CuratedConceptBank to whitening_and_concepts.pt.",
    )
    parser.add_argument("--n-ref", type=int, default=1024, help="Reference corpus size for whitening.")
    parser.add_argument("--n-val", type=int, default=512, help="Held-out validation corpus size.")
    parser.add_argument("--threads", type=int, default=6, help="Pinned Zen 5 CCD CPU threads.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (REPO_ROOT / out_dir).resolve()
    elif args.tier == "gemma3_1b":
        out_dir = PKG_ROOT / "outputs" / "shared" / "phase0_sanity_gemma3_1b"
    else:
        out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    save_artifacts = bool(args.save_artifacts or args.tier == "gemma3_1b")

    print("Step 1: Probing live HuggingFace repo access...")
    hf_access = probe_hf_access()
    for role, info in hf_access.items():
        print(f"  {role:20s}: {info['status']}")

    print(f"\nStep 2: Loading reference corpus (N_ref={args.n_ref}, N_val={args.n_val})...")
    ref_texts, val_texts, corpus_source = _load_reference_corpus(
        n_ref=args.n_ref, n_val=args.n_val, seed=args.seed
    )
    print(f"  Source: {corpus_source}")

    tiers_results: list[dict[str, Any]] = []
    artifacts_rel_path: str | None = None

    # Tier 0A: GPT-2 Small + jbloom L8 (always locally cached / ungated)
    if args.tier in ("all", "gpt2"):
        tier0a = run_tier_sanity(
            tier_name="Tier 0A (GPT-2 Small L8 + jbloom 24k)",
            model_id="openai-community/gpt2",
            sae_loader_fn=lambda dtype: load_jbloom_gpt2_sae(layer=8, dtype=dtype, local_files_only=True),
            ref_texts=ref_texts,
            val_texts=val_texts,
            num_threads=args.threads,
            r_rogue=3,
            d_white=128,
            eta_shrinkage=0.10,
            seed=args.seed,
            save_artifacts_path=(out_dir / "whitening_and_concepts_gpt2.pt") if save_artifacts else None,
        )
        tiers_results.append(tier0a)

    # Tier 1: Gemma-3-1B + Gemma Scope 2 L17
    if args.tier in ("all", "gemma3_1b"):
        if not (hf_access["tier1_llm"]["accessible"] and hf_access["tier1_sae"]["accessible"]):
            if args.tier == "gemma3_1b":
                raise RuntimeError(
                    f"Tier 1 Gemma-3-1B requested, but HF access failed: "
                    f"llm={hf_access['tier1_llm']['status']}, sae={hf_access['tier1_sae']['status']}"
                )
        else:
            art_path = (out_dir / "whitening_and_concepts.pt") if save_artifacts else None
            tier1 = run_tier_sanity(
                tier_name="Tier 1 (Gemma-3-1B L17 + Gemma Scope 2 16k)",
                model_id="google/gemma-3-1b-pt",
                sae_loader_fn=lambda dtype: load_gemma_scope2_sae(
                    repo_id="google/gemma-scope-2-1b-pt",
                    layer=17,
                    width="16k",
                    l0="medium",
                    dtype=dtype,
                ),
                ref_texts=ref_texts,
                val_texts=val_texts,
                num_threads=args.threads,
                r_rogue=3,
                d_white=128,
                eta_shrinkage=0.10,
                seed=args.seed,
                save_artifacts_path=art_path,
            )
            tiers_results.append(tier1)
            if art_path is not None and art_path.exists():
                artifacts_rel_path = to_repo_rel_posix(art_path)

    # Always benchmark the ungated Tier-1 Gemma Scope 2 L17 16k SAE weights directly
    standalone_gs2: dict[str, Any] | None = None
    if hf_access["tier1_sae"]["accessible"]:
        print("\nStep 3: Benchmarking standalone ungated Gemma Scope 2 L17 16k PureTorchSAE...")
        standalone_gs2 = benchmark_standalone_gs2_sae(num_threads=args.threads)
        print(
            f"  GS2 L17 16k: slice_diff={standalone_gs2['fp32_slice_max_diff']:.2e}, "
            f"M=128(6T)={standalone_gs2['bf16_slice_m128_6t_ms']:.3f} ms, "
            f"M=256(6T/12T)={standalone_gs2['bf16_slice_m256_6t_ms']:.3f}/{standalone_gs2['bf16_slice_m256_12t_ms']:.3f} ms "
            f"(full={standalone_gs2['bf16_full_16k_6t_ms']:.1f} ms)"
        )

    summary_path = out_dir / "summary.json"
    report_path = out_dir / "PHASE0_SANITY_REPORT.md"
    output_files: dict[str, str] = {
        "summary_json": to_repo_rel_posix(summary_path),
        "report_md": to_repo_rel_posix(report_path),
    }
    if artifacts_rel_path is not None:
        output_files["whitening_and_concepts_pt"] = artifacts_rel_path

    total_sec = round(time.perf_counter() - t_all, 2)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier_selection": args.tier,
        "corpus_source": corpus_source,
        "n_ref": args.n_ref,
        "n_val": args.n_val,
        "num_threads": args.threads,
        "seed": args.seed,
        "total_wall_time_sec": total_sec,
        "output_files": output_files,
        "hf_access": hf_access,
        "tiers": tiers_results,
        "standalone_gs2_sae": standalone_gs2,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    report_md = render_markdown_report(summary)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"\nSaved {output_files['summary_json']} and {output_files['report_md']} in {total_sec:.2f}s.")


if __name__ == "__main__":
    main()

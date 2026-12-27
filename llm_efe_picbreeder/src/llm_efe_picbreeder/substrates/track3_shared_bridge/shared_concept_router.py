"""Track 3: Shared-Weight Modular UFR Neural Concept Router Bridge (Phase 7).

Closes the missing architectural bridge between Track 1 (weight-space ``UFR+X``
on a shared-weight NEAT DAG over Wikipedia) and Track 2A (autonomously evolved
coherent English concepts in frozen ``Gemma-3-1B L17 + Gemma Scope 2`` space,
whose Phase 5B continual-edit test operated on separate text strings):

1. **Read-Only Autonomous Concept Corpus Extraction (``extract_track3_corpus_cache`` &
   ``build_seed_bridge_dataset``):**
   - Loads Track-2A's autonomously evolved coherent propositions and per-seed
     discovered semantic concepts read-only from ``outputs/paper2/phase3b_deepity_cure/runs/``
     plus clean training & strictly held-out validation/test WikiText-2 passages.
   - Encodes all passages ONCE via frozen ``Gemma-3-1B (L17)`` + ``Gemma Scope 2 (16k)``
     + frozen Phase-0 whitening, projecting passage-level centered L17 residuals into
     train-fitted frozen ZCA-whitened inputs ``X in R^{N x 8}`` (exact identity train
     covariance) and calibrated SAE concept targets ``Y in [0, 1)^{N x 8}`` (``tanh(a_k / s_k^+)``)
     for each seed's top ``C_bridge = 8`` discovered concepts. The projection is onto the SAE encoder
     directions of the 8 target concepts, so that the inputs span the targets' own directions;
     ``input_basis="residual_pca"`` takes principal axes instead.

2. **Single Unified Multi-Output Shared-Weight NEAT Router (ZERO Separate Models!):**
   - Evolves ONE unified sparse feedforward DAG ``g: R^8 -> (0, 1)^8`` sharing a single
     hidden-layer topology and weight matrix across all 8 concept outputs:
     * **Arm 1 (``efe_modular_router``):** Active Inference / Incremental Stepping-Stone
       Complexification (autonomous incremental concept recruitment ``1 -> 2 -> ... -> 8``,
       exact float64 RFF-BLR BALD epistemic value, mandatory ``ddof=0`` split-corpus
       ``V = 2`` EoT, and Clune-Mouret-Lipson connection-cost parsimony).
     * **Arm 2 (``direct_multitask_neat``):** Exact matched NEAT substrate, initial
       topology, mutation operators, and evaluation budget trained directly on fixed
       joint multi-concept MSE from Gen 0 (``lambda_epi = 0``, ``lambda_conn = 0``).

3. **Exact Lossless ``LayerizedDAG`` Ports & 3 Behavioral-Parity Dense Shared Twins:**
   - Verifies ``max|LayerizedDAG(X) - g(X)| <= 1e-5`` on EVERY multi-output port.
   - Builds **Twin A (``dense_ufr_plus_x``)** (exact lossless dense copy with all weights
     freed), **Twin B (``dense_sgd_twin``)** (identical layer widths & heterogeneous
     activations trained from scratch to matched behavioral parity on all 8 outputs),
     and **Twin C (``dense_lora_twin``)** (matched-depth dense MLP trained to parity,
     adapted during continual editing via pure-PyTorch rank-4 ``LoRAAdapterLayer``).

4. **Structural & Functional Modularity (``Q_reach``, ``Q_func``) + True Shared-Weight
   ``UFR+X`` Continual-Edit Forgetting Double-Dissociation:**
   - Single-step localized concept edit (``compat_single``) & sequential 3-step edits
     (``compat_seq3``) measuring true shared-weight forgetting MSE on the OTHER 7
     unrelated concept channels inside the SAME shared network, plus Proposition 6
     Step-1 ``W^(L)`` row-``c_1`` & Step-2 upstream off-support awakening.
   - Incompatible entangled 4-concept orthogonal XOR control (``incompat_entangled``)
     verifying genuine double-dissociation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
)
from efe_picbreeder.cppn.neat import Speciator, crossover
from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.semantic_efe import zscore_1d

from llm_efe_picbreeder.diagnostics.compositional_ufr import LoRAAdapterLayer
from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
    compute_field_psnr,
    compute_field_r2,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import _deduplicate_novel_vectors
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
    TRACK1_ACTIVATION_NAMES,
    Track1CircuitEvaluator,
    get_track1_activation_ids,
    split_connection_phenotype_preserving,
    validate_dag_invariants,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    compute_aleatoric_variance,
    compute_rkhs_eot_variance,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import load_gemma_scope2_sae
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

_CLEAN_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# 1. Track-2A Autonomous Concept Corpus & Frozen Teacher Extraction
# ---------------------------------------------------------------------------


@dataclass
class Track3ConceptSpec:
    """Metadata for one autonomously discovered Track-2A semantic concept."""

    slot: int
    scrubbed_concept_idx: int
    orig_concept_idx: int
    sae_feature_id: int
    concept_label: str
    pos_scale: float
    u_detail_v5_tight: float
    nll: float
    is_burst_refined: bool
    example_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": int(self.slot),
            "scrubbed_concept_idx": int(self.scrubbed_concept_idx),
            "orig_concept_idx": int(self.orig_concept_idx),
            "sae_feature_id": int(self.sae_feature_id),
            "concept_label": str(self.concept_label),
            "pos_scale": float(self.pos_scale),
            "u_detail_v5_tight": float(self.u_detail_v5_tight),
            "nll": float(self.nll),
            "is_burst_refined": bool(self.is_burst_refined),
            "example_text": str(self.example_text),
        }


@dataclass
class Track3SeedDataset:
    """Per-seed frozen Track-3 dataset (X in R^{N x r}, Y in [0, 1)^{N x C})."""

    seed: int
    teacher_name: str
    corpus_source: str
    concepts: list[Track3ConceptSpec]
    x_train: torch.Tensor  # (N_train, r) float32, train-fitted ZCA whitened
    y_train: torch.Tensor  # (N_train, C) float32 in [0, 1)
    x_val: torch.Tensor  # (N_val, r) float32, strictly held-out unseen passages
    y_val: torch.Tensor  # (N_val, C) float32 in [0, 1)
    is_evolved_train: torch.Tensor  # (N_train,) bool marking Track-2A evolved propositions
    split_indices: tuple[torch.Tensor, torch.Tensor]  # disjoint V=2 corpus halves of train
    func_proj: torch.Tensor  # (N_train, d_epi) frozen input-tied features phi(x_i) for the BALD embedding
    zca_mean: torch.Tensor  # (r,) float32
    zca_matrix: torch.Tensor  # (r, r) float32
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_inputs(self) -> int:
        return int(self.x_train.shape[1])

    @property
    def num_concepts(self) -> int:
        return int(self.y_train.shape[1])

    @property
    def n_train(self) -> int:
        return int(self.x_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.x_val.shape[0])

    @property
    def concept_labels(self) -> list[str]:
        return [c.concept_label for c in self.concepts]


def _collect_track2a_evolved_texts(
    phase3b_runs_dir: Path,
    seeds: Sequence[int] = (42, 137, 256, 512, 1024),
) -> tuple[list[str], list[int]]:
    """Read-only extraction of all unique Track-2A evolved coherent propositions."""
    texts: list[str] = []
    seed_tags: list[int] = []
    seen: set[str] = set()

    for s in seeds:
        for arm in ("llm_mut_cascading_efe", "llm_mut_flat_efe"):
            p = phase3b_runs_dir / f"{arm}_seed{int(s)}.json"
            if not p.exists():
                continue
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("top_elites", []):
                txt = _CLEAN_WS_RE.sub(" ", str(item.get("realized_text", ""))).strip()
                if txt and txt not in seen:
                    seen.add(txt)
                    texts.append(txt)
                    seed_tags.append(int(s))
            for br in data.get("burst_records", []):
                txt = _CLEAN_WS_RE.sub(" ", str(br.get("refined_text", ""))).strip()
                if txt and txt not in seen:
                    seen.add(txt)
                    texts.append(txt)
                    seed_tags.append(int(s))
    return texts, seed_tags


def _load_clean_wikitext_splits(
    n_wiki_train: int = 1000,
    n_wiki_val: int = 400,
    seed: int = 42,
) -> tuple[list[str], list[str], str]:
    """Load strictly disjoint clean WikiText-2 train and held-out validation+test passages."""
    from datasets import load_dataset

    def _filter_split(split_name: str, seen_keys: set[str]) -> list[str]:
        ds = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split=split_name,
            download_mode="reuse_dataset_if_exists",
        )
        out: list[str] = []
        for row in ds:
            txt = row["text"].strip()
            if not txt or txt.startswith("="):
                continue
            txt = txt.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
            txt = _CLEAN_WS_RE.sub(" ", txt).strip()
            if 90 <= len(txt) <= 340 and sum(c.isalpha() for c in txt) / max(1, len(txt)) > 0.72:
                key = txt[:60].lower()
                if key not in seen_keys:
                    seen_keys.add(key)
                    out.append(txt)
        return out

    seen_all: set[str] = set()
    train_pool = _filter_split("train", seen_all)
    val_pool = _filter_split("validation", seen_all) + _filter_split("test", seen_all)

    rng = random.Random(int(seed))
    n_tr = min(int(n_wiki_train), len(train_pool))
    n_va = min(int(n_wiki_val), len(val_pool))
    train_chosen = rng.sample(train_pool, n_tr)
    val_chosen = rng.sample(val_pool, n_va)
    return (
        train_chosen,
        val_chosen,
        "Track-2A evolved propositions + Salesforce/wikitext:wikitext-2-raw-v1 (train vs held-out val+test)",
    )


@torch.inference_mode()
def extract_or_load_track3_corpus_cache(
    *,
    cache_path: Path,
    phase0_pt_path: Path,
    phase3b_runs_dir: Path,
    model_id: str = "google/gemma-3-1b-pt",
    sae_repo_id: str = "google/gemma-scope-2-1b-pt",
    hook_layer: int = 17,
    hook_site: Literal["resid_pre", "resid_post"] = "resid_post",
    sae_width: str = "16k",
    sae_l0: str = "medium",
    n_wiki_train: int = 1000,
    n_wiki_val: int = 400,
    max_length: int = 64,
    batch_size: int = 32,
    top_q: float = 0.20,
    num_threads: int = 6,
    cpu_bf16: bool = True,
    local_files_only: bool = True,
    seeds: Sequence[int] = (42, 137, 256, 512, 1024),
    force_reextract: bool = False,
) -> dict[str, Any]:
    """Encode all Track-2A evolved + WikiText train/val passages ONCE via frozen Gemma-3-1B + SAE."""
    evo_texts_check, _ = _collect_track2a_evolved_texts(phase3b_runs_dir, seeds=seeds)
    evo_digest = hashlib.sha256(
        json.dumps(list(evo_texts_check), ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:24]
    cache_config = {
        "model_id": str(model_id),
        "sae_repo_id": str(sae_repo_id),
        "hook_layer": int(hook_layer),
        "hook_site": str(hook_site),
        "sae_width": str(sae_width),
        "sae_l0": str(sae_l0),
        "n_wiki_train": int(n_wiki_train),
        "n_wiki_val": int(n_wiki_val),
        "max_length": int(max_length),
        "top_q": float(top_q),
        "seeds": [int(s) for s in seeds],
        "evo_texts_sha256": evo_digest,
    }
    if cache_path.exists() and not force_reextract:
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            isinstance(cached, dict)
            and cached.get("cache_config") == cache_config
            and "H_train" in cached
            and "Y_127_val" in cached
        ):
            return cached

    t0 = time.perf_counter()
    torch.set_num_threads(int(num_threads))

    p0 = torch.load(phase0_pt_path, map_location="cpu", weights_only=False)
    whitening = FrozenWhiteningProjection.from_state_dict(p0["whitening_state_dict"])
    bank = p0["concept_bank"]

    scrub_path = phase3b_runs_dir / "sae_scrub_report.json"
    with open(scrub_path, "r", encoding="utf-8") as f:
        scrub = json.load(f)
    kept_orig = [int(i) for i in scrub["kept_original_indices"]]
    sae_ids_127 = bank["pos_sae_indices"][kept_orig].long().clone()
    scales_127 = bank["pos_scales"][kept_orig].float().clone()

    evo_texts, evo_seed_tags = _collect_track2a_evolved_texts(phase3b_runs_dir, seeds=seeds)
    wiki_train, wiki_val, corpus_source = _load_clean_wikitext_splits(
        n_wiki_train=n_wiki_train, n_wiki_val=n_wiki_val, seed=42
    )

    texts_train = list(evo_texts) + list(wiki_train)
    texts_val = list(wiki_val)
    is_evolved_train = torch.zeros((len(texts_train),), dtype=torch.bool)
    is_evolved_train[: len(evo_texts)] = True
    all_texts = texts_train + texts_val

    sae = load_gemma_scope2_sae(
        repo_id=sae_repo_id,
        layer=int(hook_layer),
        width=str(sae_width),
        l0=str(sae_l0),
        site=str(hook_site),
        local_files_only=local_files_only,
    )
    W_enc_127 = sae.W_enc[:, sae_ids_127].detach().cpu().float().clone()  # (d_model, 127)
    W_dec_127 = (
        sae.W_dec[sae_ids_127, :].detach().cpu().float().clone()
        if sae.W_dec is not None
        else torch.empty(0)
    )

    encoder = LLMTeacherSAEEncoder.from_pretrained(
        model_id,
        sae=sae,
        hook_layer=int(hook_layer),
        hook_site=hook_site,
        cpu_bf16=cpu_bf16,
        local_files_only=local_files_only,
        num_threads=int(num_threads),
    )

    h_chunks: list[torch.Tensor] = []
    a_chunks: list[torch.Tensor] = []
    for start in range(0, len(all_texts), int(batch_size)):
        batch = all_texts[start : start + int(batch_size)]
        out = encoder.encode_batch(
            batch,
            concept_idx=sae_ids_127,
            top_q=float(top_q),
            max_length=int(max_length),
        )
        h_chunks.append(out.pooled_residual.detach().cpu().float())
        assert out.sae_pooled is not None
        a_chunks.append(out.sae_pooled.detach().cpu().float())

    H_all = torch.cat(h_chunks, dim=0)  # (N_total, d_model)
    A_all = torch.cat(a_chunks, dim=0)  # (N_total, 127)
    Y_127_all = torch.tanh(A_all / scales_127.clamp_min(1e-6).unsqueeze(0)).clamp(0.0, 0.999999)
    Z_white_all = whitening.transform(H_all, dtype=torch.float32).detach().cpu().float()

    n_tr = len(texts_train)
    payload: dict[str, Any] = {
        "teacher_name": "gemma3_1b_l17_gemma_scope2_16k",
        "model_id": str(model_id),
        "sae_repo_id": str(sae_repo_id),
        "hook_layer": int(hook_layer),
        "hook_site": str(hook_site),
        "corpus_source": corpus_source,
        "n_evolved_track2a": len(evo_texts),
        "n_wiki_train": len(wiki_train),
        "n_wiki_val": len(wiki_val),
        "texts_train": texts_train,
        "texts_val": texts_val,
        "evolved_seed_tags": evo_seed_tags,
        "is_evolved_train": is_evolved_train,
        "kept_original_indices": kept_orig,
        "sae_ids_127": sae_ids_127,
        "scales_127": scales_127,
        "mu_ref": whitening.mu_ref.detach().cpu().float().clone(),
        "W_enc_127": W_enc_127,
        "W_dec_127": W_dec_127,
        "H_train": H_all[:n_tr].clone(),
        "H_val": H_all[n_tr:].clone(),
        "Z_white_train": Z_white_all[:n_tr].clone(),
        "Z_white_val": Z_white_all[n_tr:].clone(),
        "Y_127_train": Y_127_all[:n_tr].clone(),
        "Y_127_val": Y_127_all[n_tr:].clone(),
        "extraction_wall_time_s": float(time.perf_counter() - t0),
        "cache_config": cache_config,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(cache_path)
    return payload


def _fit_zca_whitening(
    raw_train: torch.Tensor,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit exact symmetric ZCA whitening (mean, Sigma^{-1/2}) strictly on train in float64."""
    x = raw_train.detach().cpu().double()
    mu = x.mean(dim=0)
    xc = x - mu.unsqueeze(0)
    n = max(1, int(x.shape[0]) - 1)
    cov = (xc.T @ xc) / float(n)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt = torch.rsqrt(eigvals.clamp_min(float(eps)))
    zca = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T
    return mu.float(), zca.float()


def _data_tied_functional_projection(x: torch.Tensor, d_epi: int, seed: int) -> torch.Tensor:
    r"""Frozen row features $\phi(x_i) = \sqrt{2/d}\cos(\Omega x_i + b)$ for the functional embedding.

    Each row depends on its input $x_i$, not on its row index, so a split view
    $z_v = N_v^{-1} \sum_{i \in S_v} p_i \phi(x_i)$ is a Monte Carlo estimate of the same functional
    coordinate on either split, and the two views of an input-output map agree up to sampling noise. A
    row-indexed random projection (the earlier ``QR(randn)``) made the views of disjoint splits nearly
    orthogonal even for an exact predictor (audit U1). $\Omega \sim \mathcal{N}(0, I/d_x)$ (bandwidth
    $\sqrt{d_x}$ on whitened inputs) and $b \sim U[0, 2\pi)$ are fixed by ``seed``.

    Args:
        x: ``(N, d_x)`` whitened router inputs.
        d_epi: Output dimension.
        seed: Seed of the frozen feature map.

    Returns:
        ``(N, d_epi)`` float32 features.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d_x = int(x.shape[1])
    omega = torch.randn((d_x, int(d_epi)), generator=gen, dtype=torch.float64) / math.sqrt(max(1, d_x))
    bias = torch.rand((int(d_epi),), generator=gen, dtype=torch.float64) * (2.0 * math.pi)
    phi = math.sqrt(2.0 / float(d_epi)) * torch.cos(x.detach().cpu().double() @ omega + bias)  # (N, d_epi)
    return phi.float()


def _make_stratified_v2_splits(
    is_evolved: torch.Tensor,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create disjoint V=2 corpus halves stratified across evolved Track-2A & WikiText rows."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
    evo_idx = torch.nonzero(is_evolved, as_tuple=False).reshape(-1)
    wiki_idx = torch.nonzero(~is_evolved, as_tuple=False).reshape(-1)

    def _halve(idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if int(idx.numel()) == 0:
            return idx, idx
        perm = idx[torch.randperm(int(idx.numel()), generator=gen)]
        mid = int(perm.numel()) // 2
        return perm[:mid], perm[mid:]

    e0, e1 = _halve(evo_idx)
    w0, w1 = _halve(wiki_idx)
    s0 = torch.cat([e0, w0], dim=0).sort().values
    s1 = torch.cat([e1, w1], dim=0).sort().values
    return s0.long(), s1.long()


def build_seed_bridge_dataset(
    corpus_cache: dict[str, Any],
    *,
    phase3b_runs_dir: Path,
    seed: int,
    num_concepts: int = 8,
    d_epi: int = 32,
    zca_eps: float = 1e-4,
    input_basis: Literal["target_encoder", "residual_pca"] = "target_encoder",
) -> Track3SeedDataset:
    """Build per-seed frozen (X_train, Y_train, X_val, Y_val) for Track-2A's top concepts."""
    run_path = phase3b_runs_dir / f"llm_mut_cascading_efe_seed{int(seed)}.json"
    with open(run_path, "r", encoding="utf-8") as f:
        run_data = json.load(f)

    kept_orig = [int(i) for i in corpus_cache["kept_original_indices"]]
    sae_ids_127 = corpus_cache["sae_ids_127"].long()
    scales_127 = corpus_cache["scales_127"].float()

    elites = list(run_data.get("top_elites", []))
    # Prefer V5-tight-verified concepts sorted by u_detail_v5_tight descending
    v5_passed = [e for e in elites if bool(e.get("v5_tight_pass", False))]
    v5_passed.sort(key=lambda e: float(e.get("u_detail_v5_tight", 0.0)), reverse=True)
    v5_other = [e for e in elites if not bool(e.get("v5_tight_pass", False))]
    v5_other.sort(key=lambda e: float(e.get("u_detail_v2_tight", 0.0)), reverse=True)
    ordered = v5_passed + v5_other

    chosen_specs: list[Track3ConceptSpec] = []
    seen_cidx: set[int] = set()
    for item in ordered:
        cidx = int(item["concept_idx"])
        if cidx in seen_cidx:
            continue
        seen_cidx.add(cidx)
        sae_id = int(sae_ids_127[cidx].item())
        if sae_id != int(item["sae_feature_id"]):
            raise ValueError(
                f"Seed {seed} concept_idx={cidx} SAE ID mismatch: "
                f"{sae_id} vs {item['sae_feature_id']}."
            )
        chosen_specs.append(
            Track3ConceptSpec(
                slot=len(chosen_specs),
                scrubbed_concept_idx=cidx,
                orig_concept_idx=kept_orig[cidx],
                sae_feature_id=sae_id,
                concept_label=str(item["concept_label"]),
                pos_scale=float(scales_127[cidx].item()),
                u_detail_v5_tight=float(item.get("u_detail_v5_tight", 0.0)),
                nll=float(item.get("nll", 0.0)),
                is_burst_refined=bool(item.get("is_burst_refined", False)),
                example_text=str(item.get("realized_text", "")),
            )
        )
        if len(chosen_specs) >= int(num_concepts):
            break

    if len(chosen_specs) != int(num_concepts):
        raise RuntimeError(
            f"Seed {seed}: expected {num_concepts} distinct concepts, found {len(chosen_specs)}."
        )

    c_indices = torch.tensor([c.scrubbed_concept_idx for c in chosen_specs], dtype=torch.long)
    mu_ref = corpus_cache["mu_ref"].float()
    W_enc_8 = corpus_cache["W_enc_127"][:, c_indices].float()  # (d_model, 8)

    h_tr = corpus_cache["H_train"].float() - mu_ref.unsqueeze(0)  # (N_tr, d_model)
    h_va = corpus_cache["H_val"].float() - mu_ref.unsqueeze(0)  # (N_va, d_model)
    if input_basis == "target_encoder":
        basis = W_enc_8  # the encoder directions of the targets themselves, as in the stored runs
    elif input_basis == "residual_pca":
        # Leading principal axes of the training residuals, fitted without the targets.
        _, _, vh = torch.linalg.svd(h_tr - h_tr.mean(dim=0, keepdim=True), full_matrices=False)
        basis = vh[: W_enc_8.shape[1]].T  # (d_model, 8)
    else:
        raise ValueError(f"input_basis must be 'target_encoder' or 'residual_pca', got {input_basis!r}")

    raw_tr = h_tr @ basis  # (N_tr, 8)
    raw_va = h_va @ basis  # (N_va, 8)

    zca_mean, zca_mat = _fit_zca_whitening(raw_tr, eps=zca_eps)
    x_tr = ((raw_tr - zca_mean.unsqueeze(0)) @ zca_mat).clamp(-6.0, 6.0).float()
    x_va = ((raw_va - zca_mean.unsqueeze(0)) @ zca_mat).clamp(-6.0, 6.0).float()

    y_tr = corpus_cache["Y_127_train"][:, c_indices].float().clone()
    y_va = corpus_cache["Y_127_val"][:, c_indices].float().clone()
    is_evo = corpus_cache["is_evolved_train"].bool().clone()
    split_indices = _make_stratified_v2_splits(is_evo, seed=seed)

    # Frozen, input-tied functional features for the RFF-BLR BALD observer's embedding on S^{d_epi - 1}
    func_proj = _data_tied_functional_projection(x_tr, int(d_epi), seed=int(seed) + 31337)  # (N_tr, d_epi)

    return Track3SeedDataset(
        seed=int(seed),
        teacher_name=str(corpus_cache.get("teacher_name", "gemma3_1b_l17_gemma_scope2_16k")),
        corpus_source=str(corpus_cache.get("corpus_source", "")),
        concepts=chosen_specs,
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_va,
        y_val=y_va,
        is_evolved_train=is_evo,
        split_indices=split_indices,
        func_proj=func_proj.float(),
        zca_mean=zca_mean,
        zca_matrix=zca_mat,
        metadata={
            "n_evolved_track2a": int(is_evo.sum().item()),
            "n_wiki_train": int((~is_evo).sum().item()),
            "n_wiki_val": int(x_va.shape[0]),
            "burst_records": [
                {
                    "target_concept_idx": int(b["target_concept_idx"]),
                    "target_concept": str(b["target_concept"]),
                    "refined_text": str(b.get("refined_text", "")),
                }
                for b in run_data.get("burst_records", [])
            ],
        },
    )


def make_synthetic_bridge_dataset(
    *,
    n_train: int = 320,
    n_val: int = 128,
    num_concepts: int = 8,
    d_epi: int = 24,
    seed: int = 42,
) -> Track3SeedDataset:
    """Fast deterministic synthetic 8-concept whitened bridge dataset for unit testing."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_tr_raw = torch.randn((int(n_train), int(num_concepts)), generator=gen, dtype=torch.float32)
    x_va_raw = torch.randn((int(n_val), int(num_concepts)), generator=gen, dtype=torch.float32)
    zca_mean, zca_mat = _fit_zca_whitening(x_tr_raw, eps=1e-4)
    x_tr = ((x_tr_raw - zca_mean) @ zca_mat).clamp(-6.0, 6.0)
    x_va = ((x_va_raw - zca_mean) @ zca_mat).clamp(-6.0, 6.0)

    # Modular nonlinear concept responses mimicking thresholded JumpReLU + tanh SAE targets
    def _synth_targets(x: torch.Tensor) -> torch.Tensor:
        cols: list[torch.Tensor] = []
        for c in range(int(num_concepts)):
            xc = x[:, c]
            x_nb = x[:, (c + 1) % int(num_concepts)]
            if c % 4 == 0:
                raw = torch.relu(1.4 * xc - 0.35 + 0.18 * x_nb)
            elif c % 4 == 1:
                raw = torch.relu(1.2 * xc + 0.35 * torch.tanh(xc) - 0.25)
            elif c % 4 == 2:
                raw = torch.relu(1.3 * xc - 0.2 + 0.20 * torch.exp(-0.5 * (xc - 1.2) ** 2))
            else:
                raw = torch.relu(1.5 * xc - 0.45 - 0.12 * x_nb)
            cols.append(torch.tanh(raw / 1.1).clamp(0.0, 0.99))
        return torch.stack(cols, dim=1)

    y_tr = _synth_targets(x_tr)
    y_va = _synth_targets(x_va)
    is_evo = torch.zeros((int(n_train),), dtype=torch.bool)
    is_evo[: min(40, int(n_train) // 4)] = True
    split_indices = _make_stratified_v2_splits(is_evo, seed=seed)
    func_proj = _data_tied_functional_projection(x_tr, int(d_epi), seed=int(seed) + 31337)

    specs = [
        Track3ConceptSpec(
            slot=c,
            scrubbed_concept_idx=c,
            orig_concept_idx=c,
            sae_feature_id=1000 + c,
            concept_label=f"synth_c{c:02d}",
            pos_scale=1.1,
            u_detail_v5_tight=0.90 - 0.02 * c,
            nll=3.2,
            is_burst_refined=(c < 3),
            example_text=f"Synthetic coherent proposition for concept {c}.",
        )
        for c in range(int(num_concepts))
    ]
    return Track3SeedDataset(
        seed=int(seed),
        teacher_name="synthetic_bridge_8c",
        corpus_source="synthetic_unit_test",
        concepts=specs,
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_va,
        y_val=y_va,
        is_evolved_train=is_evo,
        split_indices=split_indices,
        func_proj=func_proj.float(),
        zca_mean=zca_mean,
        zca_matrix=zca_mat,
        metadata={"n_evolved_track2a": int(is_evo.sum().item())},
    )


# ---------------------------------------------------------------------------
# 2. Single Unified Multi-Output Shared-Weight NEAT Substrate
# ---------------------------------------------------------------------------


def outputs_without_input_path(genome: Genome) -> list[int]:
    """Output nodes that no enabled path joins to an input; such an output is the same for every passage."""
    sources: dict[int, list[int]] = {}
    for c in genome.connections.values():
        if c.enabled:
            sources.setdefault(c.out_id, []).append(c.in_id)
    out: list[int] = []
    for oid in genome.output_ids():
        seen, stack = {oid}, [oid]
        while stack:
            for u in sources.get(stack.pop(), ()):
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        if not any(genome.nodes[n].kind == NodeKind.INPUT for n in seen):
            out.append(oid)
    return out


def _ensure_all_outputs_connected(
    genome: Genome,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    init_weight_std: float = 0.5,
    require_input_path: bool = False,
) -> None:
    """Ensure every output node has >= 1 enabled incoming edge for exact DAG connectivity.

    That edge may come from a hidden node whose own inputs are all switched off. With
    ``require_input_path`` an output that no path joins to an input also gets an edge from a random input.
    """
    in_counts: dict[int, int] = {oid: 0 for oid in genome.output_ids()}
    for c in genome.connections.values():
        if c.enabled and c.out_id in in_counts:
            in_counts[c.out_id] += 1

    non_outputs = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.OUTPUT]
    for oid, cnt in in_counts.items():
        if cnt > 0:
            continue
        # Try re-enabling an existing incoming disabled edge first
        existing_in = [c for c in genome.connections.values() if c.out_id == oid]
        if existing_in:
            rng.choice(existing_in).enabled = True
            continue
        # Otherwise add one random incoming edge from a valid non-output node
        candidates = [u for u in non_outputs if not genome.has_connection(u, oid) and not genome.creates_cycle(u, oid)]
        if candidates:
            u = rng.choice(candidates)
            innov = tracker.get_conn_innovation(u, oid)
            genome.connections[innov] = ConnGene(
                in_id=u,
                out_id=oid,
                weight=rng.gauss(0.0, init_weight_std),
                enabled=True,
                innovation_id=innov,
            )

    if not require_input_path:
        return
    inputs = [nid for nid, n in genome.nodes.items() if n.kind == NodeKind.INPUT]
    for oid in outputs_without_input_path(genome):
        u = rng.choice(inputs)
        existing = next((c for c in genome.connections.values() if (c.in_id, c.out_id) == (u, oid)), None)
        if existing is not None:
            existing.enabled = True
            continue
        innov = tracker.get_conn_innovation(u, oid)
        genome.connections[innov] = ConnGene(
            in_id=u, out_id=oid, weight=rng.gauss(0.0, init_weight_std), enabled=True, innovation_id=innov
        )


def create_initial_shared_router_genome(
    num_inputs: int,
    num_outputs: int,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_hidden_nodes: int = 4,
    init_edges_per_hidden: int = 2,
    init_weight_std: float = 0.7,
    init_bias_std: float = 0.25,
) -> Genome:
    """Create a minimal single-DAG multi-output NEAT genome (ZERO concept hand-wiring!).

    All ``num_outputs`` concept outputs share ONE unified hidden-layer topology and
    weight pool. Initial connections are strictly sparse and randomly assigned so
    any modularity must emerge organically through evolution!
    """
    valid_act_ids = get_track1_activation_ids(activations)
    identity_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    non_id_acts = [a for a in valid_act_ids if a != identity_id] or valid_act_ids

    nodes: dict[int, NodeGene] = {}
    input_ids = list(range(num_inputs))
    output_start = num_inputs
    output_ids = list(range(output_start, output_start + num_outputs))

    for nid in input_ids:
        nodes[nid] = NodeGene(id=nid, kind=NodeKind.INPUT, activation_id=identity_id, bias=0.0)
    for nid in output_ids:
        # Negative-shifted initial bias reflects sparse [0, 1) SAE targets (~0.1-0.2 mean)
        nodes[nid] = NodeGene(
            id=nid,
            kind=NodeKind.OUTPUT,
            activation_id=identity_id,
            bias=rng.gauss(-1.2, init_bias_std),
        )

    hidden_start = output_start + num_outputs
    n_hid = max(1, int(init_hidden_nodes))
    hidden_ids = list(range(hidden_start, hidden_start + n_hid))
    if tracker._next_node_id <= hidden_start + n_hid - 1:
        tracker._next_node_id = hidden_start + n_hid

    for nid in hidden_ids:
        nodes[nid] = NodeGene(
            id=nid,
            kind=NodeKind.HIDDEN,
            activation_id=rng.choice(non_id_acts),
            bias=rng.gauss(0.0, init_bias_std),
        )

    connections: dict[int, ConnGene] = {}

    def _add(u: int, v: int) -> None:
        if any(c.in_id == u and c.out_id == v for c in connections.values()):
            return
        innov = tracker.get_conn_innovation(u, v)
        connections[innov] = ConnGene(
            in_id=u,
            out_id=v,
            weight=rng.gauss(0.0, init_weight_std),
            enabled=True,
            innovation_id=innov,
        )

    # Sparse blind random wiring: each hidden draws k_in inputs; each output draws 1 random source
    k_in = max(1, min(num_inputs, int(init_edges_per_hidden)))
    for h in hidden_ids:
        for u in rng.sample(input_ids, k_in):
            _add(u, h)
    # Give each hidden node at least one random output target, and every output >= 1 source
    for idx_h, h in enumerate(hidden_ids):
        _add(h, output_ids[idx_h % num_outputs])
    sources_pool = input_ids + hidden_ids
    for oid in output_ids:
        if not any(c.out_id == oid for c in connections.values()):
            _add(rng.choice(sources_pool), oid)

    g = Genome(
        genome_id=tracker.next_genome_id(),
        nodes=nodes,
        connections=connections,
        parent_ids=(),
    )
    validate_dag_invariants(g)
    return g


def mutate_shared_router_genome(
    genome: Genome,
    neat_cfg: NEATConfig,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_weight_std: float = 0.75,
    init_bias_std: float = 0.30,
    localized_node_mut_prob: float = 0.45,
    prune_weak_rate: float = 0.12,
    prune_threshold: float = 0.12,
    require_input_path: bool = False,
) -> Genome:
    """DAG-invariant NEAT mutation applied IDENTICALLY across both evolutionary arms.

    Supports both global sparse mutations and concept-blind localized single-node
    perturbations (essential in multi-output DAGs so refining one sub-circuit does not
    simultaneously scramble unrelated sub-circuits).
    """
    valid_act_ids = get_track1_activation_ids(activations)
    w_min, w_max = float(neat_cfg.weight_min), float(neat_cfg.weight_max)
    b_min, b_max = float(neat_cfg.bias_min), float(neat_cfg.bias_max)

    def _clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    non_input_ids = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.INPUT]

    # 1. Weight & bias mutations (either localized blind node-neighborhood OR global sparse)
    if non_input_ids and rng.random() < localized_node_mut_prob:
        # Pick 1-2 random non-input nodes blindly (no concept peeking!) and tune their neighborhood
        k_focus = 1 if rng.random() < 0.7 else min(2, len(non_input_ids))
        focus_nodes = set(rng.sample(non_input_ids, k_focus))
        for conn in genome.connections.values():
            if conn.enabled and (conn.out_id in focus_nodes or conn.in_id in focus_nodes):
                if rng.random() < 0.75:
                    if rng.random() < neat_cfg.weight_replace_rate:
                        conn.weight = rng.gauss(0.0, init_weight_std)
                    else:
                        conn.weight += rng.gauss(0.0, neat_cfg.weight_mutate_power)
                    conn.weight = _clamp(conn.weight, w_min, w_max)
        for nid in focus_nodes:
            node = genome.nodes[nid]
            if rng.random() < 0.65:
                if rng.random() < neat_cfg.bias_replace_rate:
                    node.bias = rng.gauss(0.0, init_bias_std)
                else:
                    node.bias += rng.gauss(0.0, neat_cfg.bias_mutate_power)
                node.bias = _clamp(node.bias, b_min, b_max)
            if (
                node.kind == NodeKind.HIDDEN
                and rng.random() < neat_cfg.activation_mutate_rate
                and len(valid_act_ids) > 1
            ):
                choices = [a for a in valid_act_ids if a != node.activation_id]
                node.activation_id = rng.choice(choices)
    else:
        for conn in genome.connections.values():
            if rng.random() < neat_cfg.weight_mutate_rate:
                if rng.random() < neat_cfg.weight_replace_rate:
                    conn.weight = rng.gauss(0.0, init_weight_std)
                else:
                    conn.weight += rng.gauss(0.0, neat_cfg.weight_mutate_power)
                conn.weight = _clamp(conn.weight, w_min, w_max)
        for nid in non_input_ids:
            node = genome.nodes[nid]
            if rng.random() < neat_cfg.bias_mutate_rate:
                if rng.random() < neat_cfg.bias_replace_rate:
                    node.bias = rng.gauss(0.0, init_bias_std)
                else:
                    node.bias += rng.gauss(0.0, neat_cfg.bias_mutate_power)
                node.bias = _clamp(node.bias, b_min, b_max)
            if (
                node.kind == NodeKind.HIDDEN
                and rng.random() < neat_cfg.activation_mutate_rate
                and len(valid_act_ids) > 1
            ):
                choices = [a for a in valid_act_ids if a != node.activation_id]
                node.activation_id = rng.choice(choices)

    # 2. Structural mutation: add connection (DAG-preserving; no OUTPUT->* or *->INPUT)
    # Cap strictly on ENABLED edges so pruned/disabled historical edges never starve later complexification!
    if rng.random() < neat_cfg.add_conn_rate and genome.num_enabled_conns < neat_cfg.max_conns:
        non_outputs = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.OUTPUT]
        if non_outputs and non_input_ids:
            existing_by_pair = {(c.in_id, c.out_id): c for c in genome.connections.values()}
            for _ in range(24):
                u = rng.choice(non_outputs)
                v = rng.choice(non_input_ids)
                if u == v:
                    continue
                if (u, v) in existing_by_pair:
                    c_old = existing_by_pair[(u, v)]
                    if not c_old.enabled:
                        c_old.enabled = True
                        c_old.weight = _clamp(rng.gauss(0.0, init_weight_std), w_min, w_max)
                        break
                    continue
                if genome.creates_cycle(u, v):
                    continue
                innov = tracker.get_conn_innovation(u, v)
                if innov in genome.connections:
                    continue
                genome.connections[innov] = ConnGene(
                    in_id=u,
                    out_id=v,
                    weight=_clamp(rng.gauss(0.0, init_weight_std), w_min, w_max),
                    enabled=True,
                    innovation_id=innov,
                )
                break

    # 3. Structural mutation: phenotype-preserving add_node split
    if (
        rng.random() < neat_cfg.add_node_rate
        and len(genome.nodes) < neat_cfg.max_nodes
        and genome.num_enabled_conns + 1 <= neat_cfg.max_conns
    ):
        enabled = genome.enabled_connections()
        if enabled:
            conn = rng.choice(enabled)
            split_connection_phenotype_preserving(genome, conn, tracker)

    # 4. Safe toggle / weak-edge pruning (NEVER leaves an output with 0 enabled incoming edges)
    out_set = set(genome.output_ids())
    out_in_deg: dict[int, int] = {oid: 0 for oid in out_set}
    for c in genome.connections.values():
        if c.enabled and c.out_id in out_in_deg:
            out_in_deg[c.out_id] += 1

    if genome.connections and rng.random() < neat_cfg.toggle_conn_rate:
        conn = rng.choice(list(genome.connections.values()))
        can_disable = (
            not conn.enabled
            or (
                genome.num_enabled_conns > len(out_set)
                and (conn.out_id not in out_set or out_in_deg[conn.out_id] > 1)
            )
        )
        if can_disable:
            if conn.enabled and conn.out_id in out_set:
                out_in_deg[conn.out_id] -= 1
            elif not conn.enabled and conn.out_id in out_set:
                out_in_deg[conn.out_id] += 1
            conn.enabled = not conn.enabled

    if prune_weak_rate > 0.0 and rng.random() < prune_weak_rate:
        weak = [
            c
            for c in genome.connections.values()
            if c.enabled
            and abs(c.weight) < prune_threshold
            and (c.out_id not in out_set or out_in_deg[c.out_id] > 1)
        ]
        if weak:
            c_drop = rng.choice(weak)
            c_drop.enabled = False

    _ensure_all_outputs_connected(
        genome, tracker, rng, init_weight_std=init_weight_std, require_input_path=require_input_path
    )
    return genome


def _reproduce_shared_population(
    population: list[Genome],
    scores: list[float],
    parent_indices: list[int],
    pop_size: int,
    neat_cfg: NEATConfig,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_weight_std: float = 0.75,
    init_bias_std: float = 0.30,
    localized_node_mut_prob: float = 0.45,
    prune_weak_rate: float = 0.12,
    elite_pool_indices: list[int] | None = None,
    require_input_path: bool = False,
) -> list[Genome]:
    """Generate next generation via elitism, intra-species crossover & shared mutations."""
    tracker.reset_generation()
    next_pop: list[Genome] = []
    cands = parent_indices if elite_pool_indices is None else elite_pool_indices
    sorted_elites = sorted(cands, key=lambda i: scores[i], reverse=True)
    n_elites = min(neat_cfg.elitism, len(sorted_elites), pop_size)
    for idx in sorted_elites[:n_elites]:
        p = population[idx]
        next_pop.append(p.clone(new_genome_id=tracker.next_genome_id(), parent_ids=(p.genome_id,)))

    by_species: dict[int, list[int]] = {}
    for idx in parent_indices:
        by_species.setdefault(population[idx].species_id, []).append(idx)

    while len(next_pop) < pop_size:
        i1 = rng.choice(parent_indices)
        p1 = population[i1]
        if len(parent_indices) > 1 and rng.random() < neat_cfg.crossover_rate:
            same_sp = [j for j in by_species.get(p1.species_id, ()) if j != i1]
            i2 = rng.choice(same_sp) if same_sp else rng.choice([j for j in parent_indices if j != i1])
            child = crossover(p1, population[i2], scores[i1], scores[i2], tracker, rng)
            _ensure_all_outputs_connected(child, tracker, rng, init_weight_std=init_weight_std)
        else:
            child = p1.clone(new_genome_id=tracker.next_genome_id(), parent_ids=(p1.genome_id,))
        mutate_shared_router_genome(
            child,
            neat_cfg,
            tracker,
            rng,
            activations=activations,
            init_weight_std=init_weight_std,
            init_bias_std=init_bias_std,
            localized_node_mut_prob=localized_node_mut_prob,
            prune_weak_rate=prune_weak_rate,
            require_input_path=require_input_path,
        )
        next_pop.append(child)
    return next_pop


# ---------------------------------------------------------------------------
# 3. Evolutionary Arms: Arm 1 (EFE Modular Router) vs Arm 2 (Direct Multi-Task NEAT)
# ---------------------------------------------------------------------------


@dataclass
class Track3EvolutionConfig:
    """Matched hyperparameters for Arm 1 (efe_modular_router) & Arm 2 (direct_multitask_neat)."""

    pop_size: int = 48
    num_generations: int = 240
    num_parents: int = 12
    elitism: int = 3
    init_hidden_nodes: int = 4
    init_edges_per_hidden: int = 2
    max_nodes: int = 40
    max_conns: int = 84
    weight_mutate_rate: float = 0.28
    weight_mutate_power: float = 0.35
    bias_mutate_rate: float = 0.25
    bias_mutate_power: float = 0.28
    activation_mutate_rate: float = 0.14
    add_conn_rate: float = 0.24
    add_node_rate: float = 0.16
    toggle_conn_rate: float = 0.08
    crossover_rate: float = 0.45
    localized_node_mut_prob: float = 0.50
    prune_weak_rate: float = 0.12
    # True gives every output a path from an input. The stored runs allow an output that hangs on a hidden
    # node without inputs and is therefore constant.
    outputs_reach_inputs: bool = False
    # Arm 1 (EFE Modular Router) specific Active Inference + Stepping-Stone parameters
    lambda_epi_start: float = 0.25
    lambda_epi_end: float = 0.02
    lambda_conn: float = 0.0015
    min_floor_weight: float = 0.18
    recruit_interval: int = 14  # 8 concepts recruited by gen 98, leaving ~280 refinement gens
    boltzmann_beta: float = 5.0
    rff_dim: int = 256
    sigma0_sq: float = 0.05
    alpha_jit: float = 1.5
    device: str = "cpu"
    # One-component removals of Arm 1; the defaults are the stored runs. The connection cost is removed by
    # ``lambda_conn = 0``. ``curriculum=False`` scores all concepts from generation 0; ``floor_term=False`` drops the
    # worst-concept term; ``split_halves=False`` scores on R^2 over the whole corpus instead of the two-half score;
    # ``sampled_parents=False`` takes the best ``num_parents`` instead of sampling them.
    curriculum: bool = True
    floor_term: bool = True
    split_halves: bool = True
    sampled_parents: bool = True


@dataclass
class Track3EvolutionResult:
    """Result of evolving one single-DAG multi-output shared concept router arm."""

    arm_name: str
    seed: int
    best_genome: Genome
    total_evals: int
    generations: int
    wall_time_s: float
    train_r2_mean: float
    train_r2_per_concept: list[float]
    val_r2_mean: float
    val_r2_per_concept: list[float]
    train_mse: float
    val_mse: float
    recruitment_order: list[int]
    history: list[dict[str, Any]]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "seed": int(self.seed),
            "total_evals": int(self.total_evals),
            "generations": int(self.generations),
            "wall_time_s": float(self.wall_time_s),
            "train_r2_mean": float(self.train_r2_mean),
            "train_r2_per_concept": [float(x) for x in self.train_r2_per_concept],
            "val_r2_mean": float(self.val_r2_mean),
            "val_r2_per_concept": [float(x) for x in self.val_r2_per_concept],
            "train_mse": float(self.train_mse),
            "val_mse": float(self.val_mse),
            "num_nodes": int(self.best_genome.num_nodes),
            "num_hidden_nodes": int(len(self.best_genome.hidden_ids())),
            "num_enabled_conns": int(self.best_genome.num_enabled_conns),
            "recruitment_order": [int(c) for c in self.recruitment_order],
            "history_tail": self.history[-5:],
        }


def compute_per_concept_r2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute per-concept ``R^2`` of shape ``(..., C)`` over sample dimension ``-2``."""
    p = pred.detach().float()
    t = target.detach().float()
    n_pts = max(1, int(t.shape[-2]))
    ss_res = (t - p).pow(2).sum(dim=-2)
    t_mean = t.mean(dim=-2, keepdim=True)
    ss_tot = (t - t_mean).pow(2).sum(dim=-2)
    const_thresh = float(eps) * float(n_pts)
    safe_r2 = 1.0 - (ss_res / ss_tot.clamp_min(const_thresh))
    const_ok = torch.where(ss_res <= 10.0 * const_thresh, torch.ones_like(ss_res), torch.zeros_like(ss_res))
    return torch.where(ss_tot <= const_thresh, const_ok, safe_r2)


@torch.no_grad()
def _score_population_views(
    preds: torch.Tensor,  # (B, N_tr, C)
    y_train: torch.Tensor,  # (N_tr, C)
    split_indices: tuple[torch.Tensor, torch.Tensor],
    func_proj: torch.Tensor,  # (N_tr, d_epi)
    active_concepts: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-concept split-corpus ddof=0 EoT R^2 & functional embeddings for BALD.

    Returns:
      - ``r2_full``: ``(B, C)`` full-train per-concept R^2
      - ``r2_eot``:  ``(B, C)`` mandatory ddof=0 split-corpus V=2 EoT R^2 (``min(r2_v0, r2_v1)``)
      - ``z_views``: ``(B, 2, d_epi)`` unit-norm split-view functional embeddings for RFF-BLR
      - ``r2_views``: ``(B, 2, C)`` raw per-view R^2
    """
    s0, s1 = split_indices
    y_exp = y_train.unsqueeze(0)  # (1, N, C)
    r2_full = compute_per_concept_r2(preds, y_exp).clamp(-2.0, 1.0)  # (B, C)

    p0 = preds.index_select(1, s0)
    p1 = preds.index_select(1, s1)
    y0 = y_train.index_select(0, s0).unsqueeze(0)
    y1 = y_train.index_select(0, s1).unsqueeze(0)

    r2_0 = compute_per_concept_r2(p0, y0).clamp(-2.0, 1.0)
    r2_1 = compute_per_concept_r2(p1, y1).clamp(-2.0, 1.0)
    r2_views = torch.stack([r2_0, r2_1], dim=1)  # (B, 2, C)

    # Mandatory ddof=0 (correction=0) linear mean-minus-pop-SD EoT (V=2, kappa_amb=1.0)
    b_size, _, c_dim = r2_views.shape
    r2_eot = compute_u_eot_sd(
        r2_views.transpose(1, 2).reshape(b_size * c_dim, 2),
        kappa_amb=1.0,
    )["u_eot"].reshape(b_size, c_dim)

    # Functional-space unit embeddings on S^{d_epi - 1} for RFF-BLR BALD over active outputs
    act_idx = torch.tensor(list(active_concepts), dtype=torch.long, device=preds.device)
    # Weight active outputs by 1.0 and pool centered response profile across split views
    p0_act = p0.index_select(2, act_idx)  # (B, N0, K_act)
    p1_act = p1.index_select(2, act_idx)  # (B, N1, K_act)
    p0_c = p0_act - p0_act.mean(dim=1, keepdim=True)
    p1_c = p1_act - p1_act.mean(dim=1, keepdim=True)
    # Mean-aggregate across active channels with deterministic sign/phase shifts so distinct
    # multi-output routing solutions occupy distinct points on S^{d_epi - 1}
    # Split means of the input-tied features, so both views estimate the same functional coordinates.
    proj0 = func_proj.index_select(0, s0) / float(max(1, int(s0.numel())))  # (N0, d_epi)
    proj1 = func_proj.index_select(0, s1) / float(max(1, int(s1.numel())))  # (N1, d_epi)
    # Channel-tagged functional projection: sum_k (p_{v,k}^T proj_v) rolled by k
    d_epi = int(func_proj.shape[1])
    z0 = torch.zeros((b_size, d_epi), dtype=torch.float32, device=preds.device)
    z1 = torch.zeros((b_size, d_epi), dtype=torch.float32, device=preds.device)
    for k_pos, c_id in enumerate(active_concepts):
        shift = (int(c_id) * 3) % d_epi
        v0 = torch.matmul(p0_c[:, :, k_pos], proj0)
        v1 = torch.matmul(p1_c[:, :, k_pos], proj1)
        z0 = z0 + torch.roll(v0, shifts=shift, dims=1)
        z1 = z1 + torch.roll(v1, shifts=shift, dims=1)
    z0 = F.normalize(z0, p=2, dim=-1, eps=1e-8)
    z1 = F.normalize(z1, p=2, dim=-1, eps=1e-8)
    z_views = torch.stack([z0, z1], dim=1)  # (B, 2, d_epi)

    return r2_full, r2_eot, z_views, r2_views


def run_shared_router_evolution(
    dataset: Track3SeedDataset,
    *,
    arm: Literal["efe_modular_router", "direct_multitask_neat"],
    cfg: Track3EvolutionConfig | None = None,
    seed: int | None = None,
) -> Track3EvolutionResult:
    """Evolve ONE unified 8-output shared-weight NEAT router under Arm 1 or Arm 2."""
    t0 = time.perf_counter()
    ecfg = cfg or Track3EvolutionConfig()
    run_seed = int(dataset.seed if seed is None else seed)
    rng = random.Random(run_seed + (101 if arm == "efe_modular_router" else 202))

    num_in = dataset.num_inputs
    num_out = dataset.num_concepts
    neat_cfg = NEATConfig(
        elitism=ecfg.elitism,
        weight_mutate_rate=ecfg.weight_mutate_rate,
        weight_mutate_power=ecfg.weight_mutate_power,
        bias_mutate_rate=ecfg.bias_mutate_rate,
        bias_mutate_power=ecfg.bias_mutate_power,
        activation_mutate_rate=ecfg.activation_mutate_rate,
        add_conn_rate=ecfg.add_conn_rate,
        add_node_rate=ecfg.add_node_rate,
        toggle_conn_rate=ecfg.toggle_conn_rate,
        crossover_rate=ecfg.crossover_rate,
        max_nodes=ecfg.max_nodes,
        max_conns=ecfg.max_conns,
        compat_threshold=2.6,
    )

    tracker = InnovationTracker(initial_node_id=num_in + num_out + ecfg.init_hidden_nodes)
    speciator = Speciator(neat_cfg)
    evaluator = Track1CircuitEvaluator(
        num_inputs=num_in,
        num_outputs=num_out,
        output_mode="sigmoid",
        device=ecfg.device,
    )

    x_tr = dataset.x_train.to(ecfg.device)
    y_tr = dataset.y_train.to(ecfg.device)
    x_va = dataset.x_val.to(ecfg.device)
    y_va = dataset.y_val.to(ecfg.device)
    s0 = dataset.split_indices[0].to(ecfg.device)
    s1 = dataset.split_indices[1].to(ecfg.device)
    func_proj = dataset.func_proj.to(ecfg.device)

    # Identical initial sparse population factory for BOTH arms
    init_rng = random.Random(run_seed)
    population = [
        create_initial_shared_router_genome(
            num_inputs=num_in,
            num_outputs=num_out,
            tracker=tracker,
            rng=init_rng,
            init_hidden_nodes=ecfg.init_hidden_nodes,
            init_edges_per_hidden=ecfg.init_edges_per_hidden,
        )
        for _ in range(ecfg.pop_size)
    ]

    # Exact float64 multi-scale RFF-BLR observer for Arm 1 BALD epistemic value
    d_epi = int(func_proj.shape[1])
    observer: RffBlrObserver | None = None
    if arm == "efe_modular_router":
        observer = RffBlrObserver(
            embed_dim=d_epi,
            num_features=ecfg.rff_dim,
            lengthscales=(0.5, 0.9, 1.4),
            prior_precision=1.0,
            sigma0_sq=ecfg.sigma0_sq,
            alpha_jit=ecfg.alpha_jit,
            cholesky_refresh_interval=40,
            seed=run_seed + 55,
            device=ecfg.device,
        )

    # Incremental stepping-stone concept recruitment state (Arm 1) vs all-8 fixed (Arm 2)
    if arm == "efe_modular_router" and ecfg.curriculum:
        # Start with the highest-variance autonomously discovered concept as stepping-stone #1
        c_vars = y_tr.var(dim=0, unbiased=False)
        first_c = int(torch.argmax(c_vars).item())
        active_concepts: list[int] = [first_c]
    else:
        active_concepts = list(range(num_out))

    best_overall_genome: Genome | None = None
    best_overall_score = -float("inf")
    total_evals = 0
    history: list[dict[str, Any]] = []
    torch_gen = torch.Generator(device="cpu").manual_seed(run_seed + 888)

    for gen_idx in range(ecfg.num_generations):
        # Arm 1 autonomous incremental concept recruitment (1 -> 2 -> ... -> C)
        if (
            arm == "efe_modular_router"
            and len(active_concepts) < num_out
            and gen_idx > 0
            and (gen_idx % max(1, ecfg.recruit_interval) == 0)
        ):
            # Pick unrecruited concept with highest remaining prediction error (epistemic surprise)
            unrecruited = [c for c in range(num_out) if c not in active_concepts]
            ref_g = best_overall_genome if best_overall_genome is not None else population[0]
            ref_pred = evaluator.evaluate_batch([ref_g], x_tr)[0]
            ref_r2 = compute_per_concept_r2(ref_pred, y_tr)
            next_c = min(unrecruited, key=lambda c: float(ref_r2[c].item()))
            active_concepts.append(int(next_c))

        speciator.speciate(population, rng)
        preds = evaluator.evaluate_batch(population, x_tr)  # (B, N_tr, C)
        total_evals += len(population)

        r2_full, r2_eot, z_views, _ = _score_population_views(
            preds, y_tr, (s0, s1), func_proj, active_concepts
        )

        act_t = torch.tensor(active_concepts, dtype=torch.long, device=preds.device)
        conns_t = torch.tensor(
            [float(g.num_enabled_conns) for g in population],
            dtype=torch.float32,
            device=preds.device,
        )

        if arm == "efe_modular_router":
            assert observer is not None
            # Pragmatic score: ddof=0 split-corpus EoT R^2 over recruited concepts + min-floor
            # protection so earlier stepping-stone concepts are preserved while adding new ones.
            # During active recruitment (< num_out), grant a modest 1.5x epistemic focus weight
            # to the newly recruited stepping-stone concept so each new sub-circuit wires cleanly.
            act_eot = (r2_eot if ecfg.split_halves else r2_full).index_select(1, act_t)  # (B, K_act)
            if len(active_concepts) < num_out and len(active_concepts) > 1:
                c_w = torch.ones((len(active_concepts),), dtype=torch.float32, device=preds.device)
                c_w[-1] = 1.75
                c_w = c_w / c_w.sum()
                prag_mean = (act_eot * c_w.unsqueeze(0)).sum(dim=1)
            else:
                prag_mean = act_eot.mean(dim=1)
            prag_floor = act_eot.min(dim=1).values
            floor_w = ecfg.min_floor_weight if ecfg.floor_term else 0.0
            prag_raw = (1.0 - floor_w) * prag_mean + floor_w * prag_floor

            # Clune-Mouret-Lipson biological connection-cost parsimony
            conn_pen = float(ecfg.lambda_conn) * conns_t
            prag_net = prag_raw - conn_pen

            # Exact float64 RFF-BLR conditional BALD with V=2 RKHS EoT aleatoric variance
            psi_v = observer.features(z_views.reshape(-1, d_epi).double()).reshape(
                len(population), 2, observer.num_features
            )
            # Score at the same feature point the posterior is updated at, psi(normalize(mean_v z_v)).
            z_mean_all = F.normalize(z_views.mean(dim=1), p=2, dim=-1, eps=1e-8)
            psi_mean = observer.features(z_mean_all.double())
            rkhs_jit = compute_rkhs_eot_variance(psi_v)
            alea = compute_aleatoric_variance(
                psi_v,
                sigma0_sq=ecfg.sigma0_sq,
                alpha_jit=ecfg.alpha_jit,
            )
            epi = ((psi_mean @ observer.covariance) * psi_mean).sum(dim=-1).clamp_min(0.0)
            bald = (0.5 * torch.log1p(epi / alea.clamp_min(1e-8))).float()

            # Smoothly anneal lambda_epi once all 8 concepts are recruited for final precision
            frac = float(gen_idx) / float(max(1, ecfg.num_generations - 1))
            lam_epi = ecfg.lambda_epi_start + (ecfg.lambda_epi_end - ecfg.lambda_epi_start) * frac

            if float(prag_net.std(unbiased=False).item()) > 1e-6:
                z_prag = zscore_1d(prag_net)
            else:
                z_prag = torch.zeros_like(prag_net)
            if float(bald.std(unbiased=False).item()) > 1e-6:
                z_bald = zscore_1d(bald)
            else:
                z_bald = torch.zeros_like(bald)

            comb = z_prag + lam_epi * z_bald
            scores_list = comb.detach().cpu().tolist()
            elite_scores = prag_net.detach().cpu().tolist()

            # Boltzmann parent selection for diversity + strict top elites preserved
            logits = (comb.detach().cpu().float() * float(ecfg.boltzmann_beta))
            probs = torch.softmax(logits - logits.max(), dim=0)
            k_par = min(ecfg.num_parents, len(population))
            top_el = sorted(range(len(population)), key=lambda i: elite_scores[i], reverse=True)[: ecfg.elitism]
            rem = k_par - len(top_el)
            if not ecfg.sampled_parents:
                parents = sorted(range(len(population)), key=lambda i: scores_list[i], reverse=True)[:k_par]
            elif rem > 0:
                sampled = torch.multinomial(probs, num_samples=k_par, replacement=False, generator=torch_gen).tolist()
                parents = list(top_el)
                for idx in sampled:
                    if idx not in parents:
                        parents.append(int(idx))
                    if len(parents) >= k_par:
                        break
            else:
                parents = top_el

            # Update frozen-feature RFF-BLR posterior with selected parents' unit embeddings & RKHS jitter
            p_idx_t = torch.tensor(parents, dtype=torch.long, device=z_mean_all.device)
            observer.update(
                EncodedBatch(
                    embeddings=z_mean_all.index_select(0, p_idx_t),
                    jitter_var=rkhs_jit.index_select(0, p_idx_t).float(),
                ),
                generation=gen_idx,
            )

            # Track best full-8-concept elite once all 8 concepts are recruited
            full_8_score = ((r2_eot if ecfg.split_halves else r2_full).mean(dim=1) - conn_pen).detach().cpu()
            best_gen_i = int(torch.argmax(full_8_score).item())
            if len(active_concepts) == num_out:
                cand_sc = float(full_8_score[best_gen_i].item())
                if cand_sc > best_overall_score:
                    best_overall_score = cand_sc
                    best_overall_genome = population[best_gen_i].clone()
            else:
                best_cur_i = int(torch.argmax(prag_net).item())
                best_overall_genome = population[best_cur_i].clone()
        else:
            # Arm 2: Fixed-goal direct multi-concept variance-normalized MSE (lambda_epi=0, lambda_conn=0)
            direct_obj = r2_full.mean(dim=1)  # exact variance-normalized negative MSE across all 8 concepts
            scores_list = direct_obj.detach().cpu().tolist()
            elite_scores = scores_list
            sorted_idx = sorted(range(len(population)), key=lambda i: scores_list[i], reverse=True)
            parents = sorted_idx[: min(ecfg.num_parents, len(population))]

            best_gen_i = sorted_idx[0]
            cand_sc = float(scores_list[best_gen_i])
            if cand_sc > best_overall_score:
                best_overall_score = cand_sc
                best_overall_genome = population[best_gen_i].clone()

        if gen_idx % 20 == 0 or gen_idx == ecfg.num_generations - 1:
            g_rep = best_overall_genome if best_overall_genome is not None else population[parents[0]]
            r2_best = float(r2_full[best_gen_i].mean().item())
            r2_best_eot = float(r2_eot[best_gen_i].mean().item())
            history.append(
                {
                    "gen": int(gen_idx),
                    "active_concepts": len(active_concepts),
                    "best_r2_train": round(r2_best, 4),
                    "best_r2_eot": round(r2_best_eot, 4),
                    "best_nodes": int(g_rep.num_nodes),
                    "best_conns": int(g_rep.num_enabled_conns),
                }
            )

        if gen_idx < ecfg.num_generations - 1:
            population = _reproduce_shared_population(
                population,
                elite_scores,
                parents,
                ecfg.pop_size,
                neat_cfg,
                tracker,
                rng,
                localized_node_mut_prob=ecfg.localized_node_mut_prob,
                prune_weak_rate=ecfg.prune_weak_rate,
                elite_pool_indices=list(range(len(population))),
                require_input_path=ecfg.outputs_reach_inputs,
            )

    assert best_overall_genome is not None
    validate_dag_invariants(best_overall_genome)

    with torch.no_grad():
        pred_tr = evaluator.evaluate_batch([best_overall_genome], x_tr)[0]
        pred_va = evaluator.evaluate_batch([best_overall_genome], x_va)[0]
        tr_r2_c = compute_per_concept_r2(pred_tr, y_tr).cpu()
        va_r2_c = compute_per_concept_r2(pred_va, y_va).cpu()
        tr_mse = float(F.mse_loss(pred_tr, y_tr).item())
        va_mse = float(F.mse_loss(pred_va, y_va).item())

    return Track3EvolutionResult(
        arm_name=arm,
        seed=run_seed,
        best_genome=best_overall_genome,
        total_evals=int(total_evals),
        generations=int(ecfg.num_generations),
        wall_time_s=float(time.perf_counter() - t0),
        train_r2_mean=float(tr_r2_c.mean().item()),
        train_r2_per_concept=[float(x) for x in tr_r2_c.tolist()],
        val_r2_mean=float(va_r2_c.mean().item()),
        val_r2_per_concept=[float(x) for x in va_r2_c.tolist()],
        train_mse=tr_mse,
        val_mse=va_mse,
        recruitment_order=list(active_concepts),
        history=history,
    )


# ---------------------------------------------------------------------------
# 4. Behavioral-Parity Dense Shared-Weight Twins (Twins A, B, C + Rank-4 LoRA)
# ---------------------------------------------------------------------------


class SharedDenseMLPTwin(nn.Module):
    """Matched-depth smooth/ReLU dense MLP twin for Rank-4 LoRA continual editing."""

    def __init__(
        self,
        layer_widths: Sequence[int],
        *,
        activation: Literal["tanh", "relu"] = "tanh",
        output_mode: Literal["sigmoid", "identity", "tanh"] = "sigmoid",
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        widths = [int(w) for w in layer_widths]
        if len(widths) < 2:
            raise ValueError(f"layer_widths must have length >= 2, got {widths}.")
        self.layer_widths = widths
        self.num_inputs = widths[0]
        self.num_outputs = widths[-1]
        self.activation_name = activation
        self.output_mode = output_mode
        self.device = torch.device(device)
        self.layers = nn.ModuleList(
            [nn.Linear(widths[i], widths[i + 1], bias=True) for i in range(len(widths) - 1)]
        )
        self.num_layers = len(self.layers)
        for idx, w in enumerate(widths[1:]):
            self.register_buffer(f"_is_novel_{idx}", torch.ones(w, dtype=torch.bool))
        self.to(self.device)
        self.reinitialize(seed=seed)

    @property
    def is_novel_mask(self) -> list[torch.Tensor]:
        return [getattr(self, f"_is_novel_{idx}") for idx in range(self.num_layers)]

    @property
    def hidden_is_novel_masks(self) -> list[torch.Tensor]:
        return [getattr(self, f"_is_novel_{idx}") for idx in range(max(0, self.num_layers - 1))]

    @torch.no_grad()
    def reinitialize(self, seed: int = 42) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, nn.Linear)
            fan_in = int(layer.weight.shape[1])
            is_hid = idx < self.num_layers - 1
            gain = math.sqrt(2.0) if (is_hid and self.activation_name == "relu") else 1.0
            std = gain / math.sqrt(max(1, fan_in))
            w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
            layer.weight.copy_(w.to(self.device))
            layer.bias.fill_(0.02 if (is_hid and self.activation_name == "relu") else 0.0)

    def _act(self, h: torch.Tensor) -> torch.Tensor:
        return F.relu(h) if self.activation_name == "relu" else torch.tanh(h)

    def _map_out(self, raw: torch.Tensor) -> torch.Tensor:
        safe = torch.nan_to_num(raw, nan=0.0, posinf=50.0, neginf=-50.0)
        if self.output_mode == "sigmoid":
            return torch.sigmoid(safe)
        if self.output_mode == "tanh":
            return torch.tanh(safe)
        return safe

    def forward_with_activations(
        self, coords: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        h = coords.to(device=self.device, dtype=torch.float32)
        hiddens: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = self._act(h)
                hiddens.append(h)
        return hiddens, h, self._map_out(h)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        _, _, mapped = self.forward_with_activations(coords)
        return mapped

    def clone_model(self) -> "SharedDenseMLPTwin":
        cloned = SharedDenseMLPTwin(
            self.layer_widths,
            activation=self.activation_name,
            output_mode=self.output_mode,
            seed=0,
            device=self.device,
        )
        with torch.no_grad():
            for dst, src in zip(cloned.layers, self.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        return cloned

    def wrap_with_lora(
        self,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 42,
    ) -> tuple["SharedDenseMLPTwin", list[nn.Parameter]]:
        """Return a fresh clone with pure-PyTorch ``LoRAAdapterLayer`` wrapping EVERY Linear layer.

        Base weights are strictly frozen; at initialization ``lora_B = 0`` so initial
        forward predictions are bit-identical (``max|Delta| == 0.0``).
        """
        torch.manual_seed(int(seed))
        cloned = self.clone_model()
        lora_params: list[nn.Parameter] = []
        wrapped_layers = nn.ModuleList()
        for layer in cloned.layers:
            assert isinstance(layer, nn.Linear)
            eff_rank = max(1, min(int(rank), min(int(layer.in_features), int(layer.out_features))))
            adapter = LoRAAdapterLayer(layer, rank=eff_rank, alpha=float(alpha))
            wrapped_layers.append(adapter)
            lora_params.extend([adapter.lora_A, adapter.lora_B])
        cloned.layers = wrapped_layers
        return cloned, lora_params

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


def _train_multioutput_parity_model(
    make_fresh: Any,
    x_train: torch.Tensor,
    target_train: torch.Tensor,
    *,
    steps: int = 1800,
    lr: float = 1.2e-2,
    seed: int = 42,
    target_mean_r2: float = 0.990,
    target_min_r2: float = 0.960,
    max_restarts: int = 3,
    polish_steps: int = 900,
    grad_clip_norm: float = 5.0,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a dense shared-weight twin to strict behavioral parity on ALL C concepts."""
    x_dev = x_train.detach().float().clone()
    y_dev = target_train.detach().float().clone()
    y_var = y_dev.var(dim=0, unbiased=False).clamp_min(1e-3)  # (C,)
    inv_var_w = (1.0 / y_var)
    inv_var_w = inv_var_w / inv_var_w.mean()  # mean weight == 1.0

    def _weighted_mse(pred: torch.Tensor) -> torch.Tensor:
        per_c = (pred - y_dev).pow(2).mean(dim=0)
        return 0.4 * per_c.mean() + 0.6 * (per_c * inv_var_w).mean()

    def _run_opt(model: nn.Module, n_steps: int, p_lr: float) -> tuple[float, float, float, float, int]:
        params = list(model.parameters())
        opt = torch.optim.Adam(params, lr=p_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=p_lr * 0.02)
        best_lv = float("inf")
        best_snap: list[torch.Tensor] | None = None
        ran = 0
        for st in range(n_steps):
            ran = st + 1
            opt.zero_grad(set_to_none=True)
            pred = model(x_dev)
            loss = _weighted_mse(pred)
            lv = float(loss.item())
            if lv < best_lv:
                best_lv = lv
                if best_snap is None:
                    best_snap = [p.detach().clone() for p in params]
                else:
                    with torch.no_grad():
                        for dst, src in zip(best_snap, params):
                            dst.copy_(src.detach())
            if st % 50 == 0 and st > 0:
                with torch.no_grad():
                    r2_c = compute_per_concept_r2(pred, y_dev)
                    if float(r2_c.mean().item()) >= 0.997 and float(r2_c.min().item()) >= 0.985:
                        break
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip_norm)
            opt.step()
            sched.step()

        if best_snap is not None:
            with torch.no_grad():
                for dst, src in zip(params, best_snap):
                    dst.copy_(src)
        with torch.no_grad():
            pf = model(x_dev)
            r2_c = compute_per_concept_r2(pf, y_dev)
            mean_r2 = float(r2_c.mean().item())
            min_r2 = float(r2_c.min().item())
            mse = float(F.mse_loss(pf, y_dev).item())
            psnr = compute_field_psnr(pf, y_dev)
        return mean_r2, min_r2, mse, psnr, ran

    best_model: nn.Module | None = None
    best_key = -float("inf")
    best_stats = (0.0, 0.0, float("inf"), 0.0)
    total_steps = 0
    restarts_used = 0

    for r in range(max(1, int(max_restarts))):
        restarts_used = r + 1
        cand = make_fresh(int(seed) + r * 997)
        mr2, minr2, mse, psnr, ran = _run_opt(cand, int(steps), float(lr))
        total_steps += ran
        score_key = 0.6 * mr2 + 0.4 * minr2
        if score_key > best_key:
            best_key = score_key
            best_model = cand
            best_stats = (mr2, minr2, mse, psnr)
        if mr2 >= target_mean_r2 and minr2 >= target_min_r2:
            break

    assert best_model is not None
    if polish_steps > 0 and (best_stats[0] < target_mean_r2 or best_stats[1] < target_min_r2):
        pre_polish_state = copy.deepcopy(best_model.state_dict())
        mr2, minr2, mse, psnr, ran = _run_opt(best_model, int(polish_steps), float(lr) * 0.4)
        total_steps += ran
        if 0.6 * mr2 + 0.4 * minr2 > best_key:
            best_key = 0.6 * mr2 + 0.4 * minr2
            best_stats = (mr2, minr2, mse, psnr)
        else:
            best_model.load_state_dict(pre_polish_state)

    with torch.no_grad():
        pf = best_model(x_dev)
        per_c = [float(v) for v in compute_per_concept_r2(pf, y_dev).cpu().tolist()]
        overall_r2 = compute_field_r2(pf, y_dev)

    return best_model, {
        "mean_concept_r2": float(best_stats[0]),
        "min_concept_r2": float(best_stats[1]),
        "overall_r2": float(overall_r2),
        "per_concept_r2": per_c,
        "mse": float(best_stats[2]),
        "psnr": float(best_stats[3]),
        "parity_reached": bool(best_stats[0] >= 0.95 and best_stats[1] >= 0.90),
        "steps_run": int(total_steps),
        "restarts_used": int(restarts_used),
        "num_parameters": sum(int(p.numel()) for p in best_model.parameters()),
    }


def build_behavioral_parity_twins(
    evolved_genome: Genome,
    dataset: Track3SeedDataset,
    *,
    atol: float = 1e-5,
    twin_steps: int = 1800,
    twin_polish_steps: int = 900,
    twin_lr: float = 1.2e-2,
    max_restarts: int = 3,
    lora_min_hidden_width: int = 16,
    seed: int = 42,
    device: str = "cpu",
    count_all_twin_units: bool = True,
) -> dict[str, Any]:
    """Port evolved genome losslessly into ``LayerizedDAG`` and train Twins A, B, C to parity.

    With ``count_all_twin_units`` every hidden unit of Twin B enters its functional modularity, as for
    Twin C. ``False`` keeps the unit mask of the evolved port (registered behavior), which counts only
    the units in the positions of evolved nodes.
    """
    evaluator = Track1CircuitEvaluator(
        num_inputs=dataset.num_inputs,
        num_outputs=dataset.num_concepts,
        output_mode="sigmoid",
        device=device,
    )
    x_tr = dataset.x_train.to(device)
    x_all = torch.cat([dataset.x_train, dataset.x_val], dim=0).to(device)

    lay_evolved = LayerizedDAG(
        evolved_genome,
        num_inputs=dataset.num_inputs,
        num_outputs=dataset.num_concepts,
        output_mode="sigmoid",
        device=device,
    )
    max_port_diff = lay_evolved.verify_equivalence(
        evolved_genome, evaluator, x_all, atol=atol, strict=True
    )

    # Also verify DifferentiableDAG exact parity
    diff_dag = DifferentiableDAG(evolved_genome, output_mode="sigmoid", device=device)
    with torch.no_grad():
        ref_all = evaluator.evaluate_batch([evolved_genome], x_all)[0]
        diff_dag_max = float((ref_all - diff_dag(x_all)).abs().max().item())
        if diff_dag_max > atol:
            raise AssertionError(f"DifferentiableDAG parity failed: {diff_dag_max:.3e} > {atol:.3e}")
        target_tr = lay_evolved(x_tr).detach().clone()

    # Twin A: exact lossless dense copy (all weights freed for UFR+X!)
    dense_ufr_plus_x = lay_evolved.clone_model()

    # Twin B: identical LayerizedDAG widths & heterogeneous activations trained from scratch
    def _make_sgd_twin(run_seed: int) -> LayerizedDAG:
        m = lay_evolved.clone_model()
        m.reinitialize_lecun(seed=run_seed)
        if count_all_twin_units:
            # Trained from scratch, no hidden unit of the twin is a mere relay of an earlier value or an output node.
            for novel in m.hidden_is_novel_masks:
                novel.fill_(True)
            m.layer_specs[1:-1] = [[replace(s, neat_node_id=-1, is_novel=True) for s in specs] for specs in m.layer_specs[1:-1]]
        return m

    dense_sgd_twin, sgd_parity = _train_multioutput_parity_model(
        _make_sgd_twin,
        x_tr,
        target_tr,
        steps=twin_steps,
        lr=twin_lr,
        seed=seed + 13,
        max_restarts=max_restarts,
        polish_steps=twin_polish_steps,
    )
    assert isinstance(dense_sgd_twin, LayerizedDAG)
    sgd_parity["layer_widths"] = list(dense_sgd_twin.layer_widths)

    # Twin C: matched-depth dense MLP trained to parity (adapted via Rank-4 LoRA in continual edit!)
    raw_widths = list(lay_evolved.layer_widths)
    if len(raw_widths) == 2:
        # Guard if evolved genome had depth 1 (0 hidden layers): add 1 hidden layer for LoRA twin
        lora_widths = [raw_widths[0], max(lora_min_hidden_width, 16), raw_widths[-1]]
    else:
        lora_widths = [raw_widths[0]] + [max(int(w), int(lora_min_hidden_width)) for w in raw_widths[1:-1]] + [raw_widths[-1]]

    def _make_lora_twin(run_seed: int) -> SharedDenseMLPTwin:
        return SharedDenseMLPTwin(
            lora_widths,
            activation="tanh",
            output_mode="sigmoid",
            seed=run_seed,
            device=device,
        )

    dense_lora_twin, lora_parity = _train_multioutput_parity_model(
        _make_lora_twin,
        x_tr,
        target_tr,
        steps=twin_steps,
        lr=twin_lr,
        seed=seed + 29,
        max_restarts=max_restarts,
        polish_steps=twin_polish_steps,
    )
    assert isinstance(dense_lora_twin, SharedDenseMLPTwin)
    lora_parity["layer_widths"] = list(dense_lora_twin.layer_widths)

    return {
        "layerized_evolved": lay_evolved,
        "dense_ufr_plus_x": dense_ufr_plus_x,
        "dense_sgd_twin": dense_sgd_twin,
        "dense_lora_twin": dense_lora_twin,
        "max_port_diff": float(max_port_diff),
        "diff_dag_max_diff": float(diff_dag_max),
        "sgd_twin_parity": sgd_parity,
        "lora_twin_parity": lora_parity,
    }


# ---------------------------------------------------------------------------
# 5. Structural & Functional Sub-Circuit Modularity + Novel Internal Maps
# ---------------------------------------------------------------------------


@dataclass
class RouterModularityReport:
    """Structural reachability (Q_reach), functional Jacobian (Q_func), & novel maps report."""

    model_name: str
    layer_widths: list[int]
    total_hidden_neurons: int
    num_novel_maps: int
    novel_map_fraction: float
    active_hidden_nodes: int
    active_edge_density: float
    off_support_fraction: float
    enabled_conns: int
    # Structural bipartite output-reachability modularity (Barber / Newman-Girvan)
    q_reach: float  # in [0, 1 - 1/C]; identically 0.0 on dense MLPs
    q_reach_norm: float  # Q_reach / (1 - 1/C) in [0, 1]
    specialized_1_2_frac: float  # fraction of active hidden nodes feeding 1-2 concepts
    single_concept_frac: float  # fraction of active hidden nodes feeding exclusively 1 concept
    mean_concepts_per_hidden: float  # in [1, C]
    # Functional Jacobian-sensitivity modularity (model-agnostic: works on BOTH sparse & dense!)
    q_func: float
    q_func_norm: float
    func_concept_specificity: float  # mean max_c p_h(c) in [1/C, 1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "layer_widths": list(self.layer_widths),
            "total_hidden_neurons": int(self.total_hidden_neurons),
            "num_novel_maps": int(self.num_novel_maps),
            "novel_map_fraction": float(self.novel_map_fraction),
            "active_hidden_nodes": int(self.active_hidden_nodes),
            "active_edge_density": float(self.active_edge_density),
            "off_support_fraction": float(self.off_support_fraction),
            "enabled_conns": int(self.enabled_conns),
            "q_reach": float(self.q_reach),
            "q_reach_norm": float(self.q_reach_norm),
            "specialized_1_2_frac": float(self.specialized_1_2_frac),
            "single_concept_frac": float(self.single_concept_frac),
            "mean_concepts_per_hidden": float(self.mean_concepts_per_hidden),
            "q_func": float(self.q_func),
            "q_func_norm": float(self.q_func_norm),
            "func_concept_specificity": float(self.func_concept_specificity),
        }


def _barber_bipartite_modularity(
    adj: torch.Tensor,  # (H, C) non-negative bipartite weights
    module_assign: torch.Tensor,  # (H,) int64 in [0, C-1]
) -> tuple[float, float]:
    """Compute exact Barber (2007) bipartite Newman-Girvan modularity Q & normalized Q / (1 - 1/C)."""
    a = adj.detach().cpu().double().clamp_min(0.0)
    h_dim, c_dim = int(a.shape[0]), int(a.shape[1])
    if h_dim == 0 or c_dim <= 1:
        return 0.0, 0.0
    m = float(a.sum().item())
    if m <= 1e-12:
        return 0.0, 0.0
    k_h = a.sum(dim=1)  # (H,)
    d_c = a.sum(dim=0)  # (C,)
    assign = module_assign.detach().cpu().long()

    q_val = 0.0
    for h in range(h_dim):
        c = int(assign[h].item())
        q_val += float(a[h, c].item()) - float(k_h[h].item() * d_c[c].item()) / m
    q_raw = q_val / m
    max_q = 1.0 - 1.0 / float(c_dim)
    q_norm = q_raw / max(max_q, 1e-12)
    return float(max(0.0, q_raw)), float(max(0.0, min(1.0, q_norm)))


def compute_genome_reachability_matrix(
    genome: Genome,
    *,
    weight_eps: float = 1e-8,
) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    """Compute exact bipartite reachability ``R in {0, 1}^{H_act x C}`` and path-weight strength."""
    input_set = set(genome.input_ids())
    output_ids = genome.output_ids()
    num_out = len(output_ids)
    out_to_idx = {oid: i for i, oid in enumerate(output_ids)}

    fwd: dict[int, list[tuple[int, float]]] = {nid: [] for nid in genome.nodes}
    rev: dict[int, list[int]] = {nid: [] for nid in genome.nodes}
    for c in genome.connections.values():
        if c.enabled and abs(float(c.weight)) > weight_eps and c.in_id in genome.nodes and c.out_id in genome.nodes:
            fwd[c.in_id].append((c.out_id, abs(float(c.weight))))
            rev[c.out_id].append(c.in_id)

    # Nodes reachable from any input
    from_in: set[int] = set(input_set)
    q_in: deque[int] = deque(input_set)
    while q_in:
        u = q_in.popleft()
        for v, _ in fwd[u]:
            if v not in from_in:
                from_in.add(v)
                q_in.append(v)

    # For each node, compute strongest absolute path strength to each output via reverse topo DP
    depths = genome.topological_depths()
    topo_rev = sorted(genome.nodes.keys(), key=lambda nid: depths[nid], reverse=True)
    path_strength: dict[int, torch.Tensor] = {
        nid: torch.zeros((num_out,), dtype=torch.float64) for nid in genome.nodes
    }
    for oid, idx in out_to_idx.items():
        path_strength[oid][idx] = 1.0
    for u in topo_rev:
        if u in out_to_idx:
            continue
        acc = torch.zeros((num_out,), dtype=torch.float64)
        for v, w_abs in fwd[u]:
            acc = acc + w_abs * path_strength[v]
        path_strength[u] = acc

    active_hiddens: list[int] = []
    reach_rows: list[torch.Tensor] = []
    strength_rows: list[torch.Tensor] = []
    for hid in genome.hidden_ids():
        if hid not in from_in:
            continue
        ps = path_strength[hid]
        r_row = (ps > 1e-12).double()
        if float(r_row.sum().item()) > 0.0:
            active_hiddens.append(hid)
            reach_rows.append(r_row)
            strength_rows.append(ps)

    if not reach_rows:
        return (
            torch.zeros((0, num_out), dtype=torch.float64),
            [],
            torch.zeros((0, num_out), dtype=torch.float64),
        )
    return torch.stack(reach_rows, dim=0), active_hiddens, torch.stack(strength_rows, dim=0)


def compute_functional_jacobian_modularity(
    model: LayerizedDAG | SharedDenseMLPTwin,
    coords: torch.Tensor,
    *,
    max_samples: int | None = None,
    active_std_eps: float = 1e-4,
    count_output_nodes: bool = True,
) -> tuple[float, float, float]:
    """Compute exact functional sensitivity modularity ``(Q_func, Q_func_norm, specificity)``.

    A hidden unit counts if it computes a value of its own, which a relay unit of a layered port does not.
    The layered port of a router also puts every output node that lies less deep than the deepest one into
    a hidden layer. ``count_output_nodes=False`` leaves these nodes out, so that the evolved hidden nodes
    remain. The rule is the same for twins: one that keeps the unit marks of the port is counted at the
    positions of the evolved hidden nodes, and one whose units are all marked as its own has neither a
    relay unit nor an output node in a hidden layer, so that every hidden unit counts, as in
    ``SharedDenseMLPTwin``. The default counts the output nodes, as the stored runs do.

    Uses every row of ``coords`` by default. With ``max_samples`` set, an evenly spaced subset is taken
    instead of a prefix: training inputs are stored evolved texts first, so a prefix over-represents them.
    """
    n_rows = int(coords.shape[0])
    if max_samples is not None and int(max_samples) < n_rows:
        idx = torch.linspace(0, n_rows - 1, steps=int(max_samples)).round().long().to(coords.device)
        coords = coords.index_select(0, idx)
    x = (
        coords
        .detach()
        .to(device=model.device, dtype=torch.float32)
        .clone()
        .requires_grad_(True)
    )
    is_layerized = isinstance(model, LayerizedDAG)
    num_layers = model.num_layers
    if num_layers <= 1:
        return 0.0, 0.0, 0.0

    # Forward pass saving intermediate hidden tensors with requires_grad=True via retain_grad
    h = x
    hidden_tensors: list[torch.Tensor] = []
    for idx, layer in enumerate(model.layers):
        pre = layer(h)
        if is_layerized:
            h = model._apply_layer_activation(idx, pre)
        elif idx < num_layers - 1:
            h = model._act(pre)
        else:
            h = pre
        if idx < num_layers - 1:
            h.retain_grad()
            hidden_tensors.append(h)

    raw_out = h
    mapped = (
        torch.sigmoid(raw_out.clamp(-50.0, 50.0))
        if model.output_mode == "sigmoid"
        else (torch.tanh(raw_out) if model.output_mode == "tanh" else raw_out)
    )
    num_out = int(mapped.shape[1])

    # Accumulate sensitivity S_{h, c} = E_x[|d y_c / d a_h|] * SD(a_h) across all novel/active units
    sens_blocks: list[list[torch.Tensor]] = [[] for _ in range(len(hidden_tensors))]
    for c in range(num_out):
        for ht in hidden_tensors:
            if ht.grad is not None:
                ht.grad.zero_()
        loss_c = mapped[:, c].sum()
        loss_c.backward(retain_graph=(c < num_out - 1))
        for l_i, ht in enumerate(hidden_tensors):
            g = ht.grad
            if g is None:
                s_col = torch.zeros((int(ht.shape[1]),), dtype=torch.float64)
            else:
                sd_h = ht.detach().std(dim=0, unbiased=False).double()
                s_col = (g.detach().abs().mean(dim=0).double() * sd_h).cpu()
            sens_blocks[l_i].append(s_col)

    # Filter to structurally novel (for LayerizedDAG) AND non-constant hidden units
    skipped_ids = {s.neat_node_id for s in model.layer_specs[-1]} if is_layerized and not count_output_nodes else set()
    rows: list[torch.Tensor] = []
    for l_i, ht in enumerate(hidden_tensors):
        s_mat = torch.stack(sens_blocks[l_i], dim=1)  # (w_l, C)
        sd_h = ht.detach().cpu().std(dim=0, unbiased=False)
        novel_m = model.hidden_is_novel_masks[l_i].detach().cpu() if is_layerized else torch.ones((int(ht.shape[1]),), dtype=torch.bool)
        for j in range(int(ht.shape[1])):
            if skipped_ids and model.layer_specs[l_i + 1][j].neat_node_id in skipped_ids:
                continue
            if bool(novel_m[j].item()) and float(sd_h[j].item()) > active_std_eps and float(s_mat[j].sum().item()) > 1e-10:
                rows.append(s_mat[j])

    if not rows:
        return 0.0, 0.0, 0.0
    S = torch.stack(rows, dim=0)  # (H_act, C)
    p_norm = S / S.sum(dim=1, keepdim=True).clamp_min(1e-12)
    specificity = float(p_norm.max(dim=1).values.mean().item())
    assign = torch.argmax(S, dim=1)
    q_func, q_func_norm = _barber_bipartite_modularity(S, assign)
    return q_func, q_func_norm, specificity


def analyze_router_modularity_and_maps(
    model_name: str,
    model: LayerizedDAG | SharedDenseMLPTwin,
    coords: torch.Tensor,
    *,
    genome: Genome | None = None,
    corr_threshold: float = 0.98,
    count_output_nodes: bool = True,
) -> RouterModularityReport:
    """Compute Novel Internal Maps (|rho|<=0.98), Structural Q_reach, and Functional Q_func.

    ``count_output_nodes`` goes to :func:`compute_functional_jacobian_modularity` and touches no other field.
    """
    x = coords.detach().cpu().float()
    with torch.no_grad():
        h_list_dev, _, _ = model.forward_with_activations(x.to(model.device))
        h_list = [h.detach().cpu().float() for h in h_list_dev]

    num_novel, _ = _deduplicate_novel_vectors(h_list, x, corr_threshold=corr_threshold)
    total_hidden = sum(int(h.shape[1]) for h in h_list)
    novel_frac = float(num_novel / max(1, total_hidden))

    if genome is not None and isinstance(model, LayerizedDAG):
        R, act_hids, strength = compute_genome_reachability_matrix(genome)
        active_hidden_nodes = len(act_hids)
        off_supp = float(model.off_support_fraction)
        edge_dens = 1.0 - off_supp
        enabled_conns = int(genome.num_enabled_conns)
        if active_hidden_nodes > 0:
            fanouts = R.sum(dim=1)
            spec_12 = float((fanouts <= 2.0).double().mean().item())
            spec_1 = float((fanouts <= 1.0).double().mean().item())
            mean_c = float(fanouts.mean().item())
            assign = torch.argmax(strength, dim=1)
            q_reach, q_reach_norm = _barber_bipartite_modularity(R, assign)
        else:
            spec_12, spec_1, mean_c, q_reach, q_reach_norm = 0.0, 0.0, 0.0, 0.0, 0.0
    else:
        # Dense shared network: every hidden neuron connects structurally to all C outputs!
        active_hidden_nodes = total_hidden
        off_supp = 0.0
        edge_dens = 1.0
        enabled_conns = sum(int(lyr.weight.numel()) for lyr in model.layers if hasattr(lyr, "weight"))
        spec_12 = 0.0
        spec_1 = 0.0
        mean_c = float(model.num_outputs)
        q_reach = 0.0
        q_reach_norm = 0.0

    q_func, q_func_norm, specificity = compute_functional_jacobian_modularity(
        model, coords, count_output_nodes=count_output_nodes
    )

    return RouterModularityReport(
        model_name=model_name,
        layer_widths=list(model.layer_widths),
        total_hidden_neurons=total_hidden,
        num_novel_maps=num_novel,
        novel_map_fraction=novel_frac,
        active_hidden_nodes=active_hidden_nodes,
        active_edge_density=edge_dens,
        off_support_fraction=off_supp,
        enabled_conns=enabled_conns,
        q_reach=q_reach,
        q_reach_norm=q_reach_norm,
        specialized_1_2_frac=spec_12,
        single_concept_frac=spec_1,
        mean_concepts_per_hidden=mean_c,
        q_func=q_func,
        q_func_norm=q_func_norm,
        func_concept_specificity=specificity,
    )


# ---------------------------------------------------------------------------
# 6. TRUE Shared-Weight Continual-Edit UFR+X Forgetting Double-Dissociation
# ---------------------------------------------------------------------------


@dataclass
class SharedEditResult:
    """Single-condition result inside the Track-3 shared-weight continual-edit benchmark."""

    model_kind: str
    optimizer: str
    edit_kind: str  # compat_single | compat_seq3 | incompat_entangled
    num_trainable_params: int
    target_mse_init: float
    target_mse_final: float
    target_adapt_ratio: float
    other_channels_forgetting_mse: float  # Primary shared-weight forgetting on OTHER concepts!
    other_channels_val_forgetting_mse: float  # Same on strictly unseen WikiText validation!
    same_channel_outside_mse: float
    prev_edited_forgetting_mse: float = 0.0  # Populated on compat_seq3
    cumulative_untouched5_mse: float = 0.0  # Populated on compat_seq3
    cumulative_untouched5_val_mse: float = 0.0  # Populated on compat_seq3 (unseen val)
    step1_wL_row_awaken_frac: float = 0.0  # Prop. 6 Step-1 W^(L) row-c1 off-support awakening!
    step1_active_grad_awaken_frac: float = 0.0  # Prop. 6 Step-1 all active-grad off-support awakening!
    step2_cascade_awaken_frac: float = 0.0  # Prop. 6 Step-2 upstream cascade awakening!
    # The three ``*_awaken_frac`` fields above use |w_t - w_0| > 0.5 * lr over weights
    # pre-filtered to |g| > 1e-10 (Step-1 fields). That threshold is optimizer-dependent:
    # Adam's first step is lr * g / (|g| + eps), about lr for any nonzero g, so under
    # Adam the Step-1 fractions are about 1.0 by construction; under SGD the threshold
    # tests |g_clipped| > 0.5. Do not compare them across optimizers. The
    # ``*_grad_support_frac`` siblings below are optimizer-independent: the fraction of
    # the population with |dL/dw| > 1e-12 (pre-clip gradient) at that step, where the
    # population is the UNFILTERED off-support set (row c1 of W^(L); all layers) for
    # Step 1, and the Step-1 zero-gradient upstream off-support set for Step 2.
    step1_wL_row_grad_support_frac: float = 0.0
    step1_active_grad_support_frac: float = 0.0
    step2_cascade_grad_support_frac: float = 0.0
    # Drift over the channels that both evolved routers have learned, beside the means over all
    # channels above. A channel the router never learned has a near-constant output that hardly
    # drifts. None when no learned channel is left outside the edit.
    other_learned_forgetting_mse: float | None = None
    other_learned_val_forgetting_mse: float | None = None
    cumulative_untouched_learned_mse: float | None = None  # Populated on compat_seq3
    cumulative_untouched_learned_val_mse: float | None = None  # Populated on compat_seq3 (unseen val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_kind": self.model_kind,
            "optimizer": self.optimizer,
            "edit_kind": self.edit_kind,
            "num_trainable_params": int(self.num_trainable_params),
            "target_mse_init": float(self.target_mse_init),
            "target_mse_final": float(self.target_mse_final),
            "target_adapt_ratio": float(self.target_adapt_ratio),
            "other_channels_forgetting_mse": float(self.other_channels_forgetting_mse),
            "other_channels_val_forgetting_mse": float(self.other_channels_val_forgetting_mse),
            "same_channel_outside_mse": float(self.same_channel_outside_mse),
            "prev_edited_forgetting_mse": float(self.prev_edited_forgetting_mse),
            "cumulative_untouched5_mse": float(self.cumulative_untouched5_mse),
            "cumulative_untouched5_val_mse": float(self.cumulative_untouched5_val_mse),
            "step1_wL_row_awaken_frac": float(self.step1_wL_row_awaken_frac),
            "step1_active_grad_awaken_frac": float(self.step1_active_grad_awaken_frac),
            "step2_cascade_awaken_frac": float(self.step2_cascade_awaken_frac),
            "step1_wL_row_grad_support_frac": float(self.step1_wL_row_grad_support_frac),
            "step1_active_grad_support_frac": float(self.step1_active_grad_support_frac),
            "step2_cascade_grad_support_frac": float(self.step2_cascade_grad_support_frac),
            "other_learned_forgetting_mse": self.other_learned_forgetting_mse,
            "other_learned_val_forgetting_mse": self.other_learned_val_forgetting_mse,
            "cumulative_untouched_learned_mse": self.cumulative_untouched_learned_mse,
            "cumulative_untouched_learned_val_mse": self.cumulative_untouched_learned_val_mse,
        }


def _grad_support_frac(grads: Sequence[torch.Tensor], masks: Sequence[torch.Tensor], tol: float = 1e-12) -> float:
    r"""Optimizer-independent support fraction $|\{i \in \mathcal{M} : |g_i| > \mathrm{tol}\}| / |\mathcal{M}|$.

    $\mathcal{M}$ pools the True entries of every mask; returns 0.0 when it is empty.
    """
    parts = [(g.abs()[m] > float(tol)).float() for g, m in zip(grads, masks) if bool(m.any().item())]
    if not parts:
        return 0.0
    return float(torch.cat(parts).mean().item())


#: A concept channel counts as learned when the router's train ``R^2`` on it exceeds this value.
LEARNED_R2_MIN = 0.05


def learned_channel_slots(
    base_preds: Sequence[torch.Tensor], y_train: torch.Tensor, r2_min: float = LEARNED_R2_MIN
) -> list[int]:
    """Channels whose train ``R^2`` exceeds ``r2_min`` in every prediction ``(N, C)`` of ``base_preds``."""
    r2 = torch.stack([compute_per_concept_r2(p, y_train) for p in base_preds]).min(dim=0).values  # (C,)
    return [c for c in range(int(r2.numel())) if float(r2[c].item()) > float(r2_min)]


def select_edit_slots(dataset: Track3SeedDataset, learned: Sequence[int] | None, n_slots: int = 3) -> list[int]:
    """Concept channels to edit: burst-refined concepts first, then slot order.

    With ``learned`` given, those channels come before all others, so an unlearned channel is edited
    only when fewer than ``n_slots`` channels are learned. ``None`` ignores what the routers learned.
    """
    burst = [c.slot for c in dataset.concepts if c.is_burst_refined]
    order = list(dict.fromkeys(burst + [c.slot for c in dataset.concepts]))
    if learned is not None:
        known = {int(s) for s in learned}
        order.sort(key=lambda s: s not in known)  # stable: keeps the order within each group
    return order[:n_slots]


def _channel_drift(after: torch.Tensor, before: torch.Tensor, cols: Sequence[int]) -> float | None:
    """Mean squared change over the output channels ``cols``; ``None`` for an empty list."""
    if not cols:
        return None
    idx = torch.tensor(list(cols), dtype=torch.long, device=after.device)
    return float((after.index_select(1, idx) - before.index_select(1, idx)).pow(2).mean().item())


def _build_concept_edit_mask_and_target(
    x_train: torch.Tensor,
    y_true: torch.Tensor,
    base_pred: torch.Tensor,
    is_evolved: torch.Tensor,
    concept_slot: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build localized active/evolved concept basin mask & smooth boost target for channel c."""
    c = int(concept_slot)
    yc_true = y_true[:, c].detach().cpu().float()
    yc_base = base_pred[:, c].detach().cpu().float()
    # Select evolved Track-2A examples activating concept c PLUS top active corpus basin (~28%)
    q72 = float(torch.quantile(yc_true, 0.72).item())
    active = (yc_true >= max(q72, 0.05)) | (is_evolved.cpu() & (yc_true > 0.05))
    frac = float(active.float().mean().item())
    if frac < 0.12 or frac > 0.65:
        xc = x_train[:, c].detach().cpu().float()
        thresh = float(torch.quantile(xc, 0.72).item())
        active = xc >= thresh
    mask = active.float()
    y_edit = (0.78 * yc_base + 0.19).clamp(0.02, 0.98)
    return mask, y_edit


def _run_compat_single_edit(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    concept_slot: int,
    mask: torch.Tensor,
    y_edit_c: torch.Tensor,
    *,
    model_kind: str,
    optimizer_kind: Literal["adam", "sgd"],
    steps: int,
    lr: float,
    grad_clip_norm: float = 5.0,
    learned_slots: Sequence[int] = (),
) -> SharedEditResult:
    """Execute single-step localized edit on ONE concept channel c1, measuring drift on OTHER 7."""
    dev = trainable_params[0].device
    x_tr = x_train.detach().to(device=dev, dtype=torch.float32).clone()
    x_va = x_val.detach().to(device=dev, dtype=torch.float32).clone()
    m_dev = mask.detach().to(device=dev, dtype=torch.float32).clone()
    inv_m = 1.0 - m_dev
    y_tgt = y_edit_c.detach().to(device=dev, dtype=torch.float32).clone()
    m_sum = float(m_dev.sum().item())
    inv_sum = float(inv_m.sum().item())
    c = int(concept_slot)

    with torch.no_grad():
        pred_tr_0 = model(x_tr).detach().clone()  # (N_tr, C)
        pred_va_0 = model(x_va).detach().clone()  # (N_va, C)
        mse_init = float((((pred_tr_0[:, c] - y_tgt) ** 2) * m_dev).sum().item() / max(1.0, m_sum))

    num_c = int(pred_tr_0.shape[1])
    other_cols = [j for j in range(num_c) if j != c]
    other_idx = torch.tensor(other_cols, dtype=torch.long, device=dev)

    opt: torch.optim.Optimizer = (
        torch.optim.Adam(trainable_params, lr=float(lr))
        if optimizer_kind == "adam"
        else torch.optim.SGD(trainable_params, lr=float(lr))
    )

    track_prop6 = isinstance(model, LayerizedDAG) and model_kind == "dense_ufr_plus_x"
    step1_row_awaken = 0.0
    step1_act_awaken = 0.0
    step2_casc_awaken = 0.0
    step1_row_gs = 0.0
    step1_act_gs = 0.0
    step2_casc_gs = 0.0
    w_init_all: list[torch.Tensor] = []
    off_masks_all: list[torch.Tensor] = []
    prev_zero_grad_off: list[torch.Tensor] = []

    if track_prop6:
        assert isinstance(model, LayerizedDAG)
        w_init_all = [lyr.weight.detach().clone() for lyr in model.layers]
        off_masks_all = [~sm.to(dev) for sm in model.support_masks]

    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        pred = model(x_tr)
        loss = (((pred[:, c] - y_tgt) ** 2) * m_dev).sum() / max(1.0, m_sum)
        loss.backward()

        # Record exact Step-1 gradient support BEFORE clipping/step for Proposition 6 audit
        if track_prop6 and step == 0:
            assert isinstance(model, LayerizedDAG)
            step1_grads = [
                lyr.weight.grad.detach().clone() if lyr.weight.grad is not None else torch.zeros_like(lyr.weight)
                for lyr in model.layers
            ]
            # Track off-support zeros in upstream layers that had exact-zero grad on Step 1
            prev_zero_grad_off = [
                off_m & (g.abs() <= 1e-10)
                for off_m, g in zip(off_masks_all[:-1], step1_grads[:-1])
            ]
            # Optimizer-independent Step-1 gradient support over the unfiltered off-support sets
            step1_row_gs = _grad_support_frac([step1_grads[-1][c]], [off_masks_all[-1][c]])
            step1_act_gs = _grad_support_frac(step1_grads, off_masks_all)

        if track_prop6 and step == 1 and prev_zero_grad_off:
            assert isinstance(model, LayerizedDAG)
            step2_grads = [
                lyr.weight.grad.detach() if lyr.weight.grad is not None else torch.zeros_like(lyr.weight)
                for lyr in model.layers[:-1]
            ]
            step2_casc_gs = _grad_support_frac(step2_grads, prev_zero_grad_off)

        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
        opt.step()

        if track_prop6 and step == 0:
            assert isinstance(model, LayerizedDAG)
            with torch.no_grad():
                # 1) Exact Prop. 6 Step-1 W^(L) row-c1 off-support awakening!
                wL_dw = (model.layers[-1].weight.detach() - w_init_all[-1]).abs()[c]
                off_row_c = off_masks_all[-1][c] & (step1_grads[-1][c].abs() > 1e-10)
                if bool(off_row_c.any().item()):
                    step1_row_awaken = float((wL_dw[off_row_c] > 0.5 * lr).float().mean().item())
                # 2) All active-gradient off-support weights across all layers
                act_dws = [
                    (lyr.weight.detach() - w0).abs()[off_m & (g.abs() > 1e-10)]
                    for lyr, w0, off_m, g in zip(model.layers, w_init_all, off_masks_all, step1_grads)
                    if bool((off_m & (g.abs() > 1e-10)).any().item())
                ]
                if act_dws:
                    step1_act_awaken = float((torch.cat(act_dws) > 0.5 * lr).float().mean().item())

        if track_prop6 and step == 1 and prev_zero_grad_off:
            assert isinstance(model, LayerizedDAG)
            with torch.no_grad():
                # Step-2 backward cascade into previously-isolated upstream off-support zeros!
                casc_dws = [
                    (lyr.weight.detach() - w0).abs()[z_m]
                    for lyr, w0, z_m in zip(model.layers[:-1], w_init_all[:-1], prev_zero_grad_off)
                    if bool(z_m.any().item())
                ]
                if casc_dws:
                    step2_casc_awaken = float((torch.cat(casc_dws) > 0.5 * lr).float().mean().item())

    with torch.no_grad():
        pred_tr_1 = model(x_tr)
        pred_va_1 = model(x_va)
        mse_final = float((((pred_tr_1[:, c] - y_tgt) ** 2) * m_dev).sum().item() / max(1.0, m_sum))
        other_tr_mse = float(
            (pred_tr_1.index_select(1, other_idx) - pred_tr_0.index_select(1, other_idx)).pow(2).mean().item()
        )
        other_va_mse = float(
            (pred_va_1.index_select(1, other_idx) - pred_va_0.index_select(1, other_idx)).pow(2).mean().item()
        )
        same_out_mse = float(
            (((pred_tr_1[:, c] - pred_tr_0[:, c]) ** 2) * inv_m).sum().item() / max(1.0, inv_sum)
        )
        other_learned = [j for j in learned_slots if int(j) != c]
        other_learned_tr = _channel_drift(pred_tr_1, pred_tr_0, other_learned)
        other_learned_va = _channel_drift(pred_va_1, pred_va_0, other_learned)

    return SharedEditResult(
        model_kind=model_kind,
        optimizer=optimizer_kind,
        edit_kind="compat_single",
        num_trainable_params=sum(int(p.numel()) for p in trainable_params),
        target_mse_init=mse_init,
        target_mse_final=mse_final,
        target_adapt_ratio=float(mse_final / max(mse_init, 1e-12)),
        other_channels_forgetting_mse=other_tr_mse,
        other_channels_val_forgetting_mse=other_va_mse,
        same_channel_outside_mse=same_out_mse,
        step1_wL_row_awaken_frac=step1_row_awaken,
        step1_active_grad_awaken_frac=step1_act_awaken,
        step2_cascade_awaken_frac=step2_casc_awaken,
        step1_wL_row_grad_support_frac=step1_row_gs,
        step1_active_grad_support_frac=step1_act_gs,
        step2_cascade_grad_support_frac=step2_casc_gs,
        other_learned_forgetting_mse=other_learned_tr,
        other_learned_val_forgetting_mse=other_learned_va,
    )


def _run_compat_seq3_edit(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    edit_slots: Sequence[int],
    masks: Sequence[torch.Tensor],
    y_edits: Sequence[torch.Tensor],
    *,
    model_kind: str,
    optimizer_kind: Literal["adam", "sgd"],
    steps_per_edit: int,
    lr: float,
    grad_clip_norm: float = 5.0,
    learned_slots: Sequence[int] = (),
) -> SharedEditResult:
    """Sequential 3-step localized concept edits (c1 -> c2 -> c3) inside ONE shared network."""
    dev = trainable_params[0].device
    x_tr = x_train.detach().to(device=dev, dtype=torch.float32).clone()
    x_va = x_val.detach().to(device=dev, dtype=torch.float32).clone()

    with torch.no_grad():
        pred_tr_orig = model(x_tr).detach().clone()
        pred_va_orig = model(x_va).detach().clone()

    num_c = int(pred_tr_orig.shape[1])
    untouched = [j for j in range(num_c) if j not in set(int(s) for s in edit_slots)]
    untouched_idx = torch.tensor(untouched, dtype=torch.long, device=dev)

    # Fresh optimizer per sequential edit step (standard continual learning boundary)
    adapt_ratios: list[float] = []
    step_inits: list[float] = []
    step_finals: list[float] = []
    step_other_tr: list[float] = []
    step_other_va: list[float] = []
    step_same_out: list[float] = []
    step_learned_tr: list[float] = []
    step_learned_va: list[float] = []
    prev_edit_drifts: list[float] = []
    prev_snapshots: dict[int, torch.Tensor] = {}

    for slot, mask_cpu, y_ed_cpu in zip(edit_slots, masks, y_edits):
        c = int(slot)
        m_dev = mask_cpu.detach().to(device=dev, dtype=torch.float32).clone()
        inv_m = 1.0 - m_dev
        y_tgt = y_ed_cpu.detach().to(device=dev, dtype=torch.float32).clone()
        m_sum = float(m_dev.sum().item())
        inv_sum = float(inv_m.sum().item())
        other_idx = torch.tensor([j for j in range(num_c) if j != c], dtype=torch.long, device=dev)

        with torch.no_grad():
            pred_tr_before = model(x_tr).detach().clone()
            pred_va_before = model(x_va).detach().clone()
            mse_i = float((((pred_tr_before[:, c] - y_tgt) ** 2) * m_dev).sum().item() / max(1.0, m_sum))

        opt: torch.optim.Optimizer = (
            torch.optim.Adam(trainable_params, lr=float(lr))
            if optimizer_kind == "adam"
            else torch.optim.SGD(trainable_params, lr=float(lr))
        )
        for _ in range(int(steps_per_edit)):
            opt.zero_grad(set_to_none=True)
            pred = model(x_tr)
            loss = (((pred[:, c] - y_tgt) ** 2) * m_dev).sum() / max(1.0, m_sum)
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
            opt.step()

        with torch.no_grad():
            pred_tr_after = model(x_tr).detach().clone()
            pred_va_after = model(x_va).detach().clone()
            mse_f = float((((pred_tr_after[:, c] - y_tgt) ** 2) * m_dev).sum().item() / max(1.0, m_sum))
            step_inits.append(mse_i)
            step_finals.append(mse_f)
            adapt_ratios.append(mse_f / max(mse_i, 1e-12))
            step_other_tr.append(
                float((pred_tr_after.index_select(1, other_idx) - pred_tr_before.index_select(1, other_idx)).pow(2).mean().item())
            )
            step_other_va.append(
                float((pred_va_after.index_select(1, other_idx) - pred_va_before.index_select(1, other_idx)).pow(2).mean().item())
            )
            step_same_out.append(
                float((((pred_tr_after[:, c] - pred_tr_before[:, c]) ** 2) * inv_m).sum().item() / max(1.0, inv_sum))
            )
            other_learned = [j for j in learned_slots if int(j) != c]
            if other_learned:
                step_learned_tr.append(_channel_drift(pred_tr_after, pred_tr_before, other_learned))
                step_learned_va.append(_channel_drift(pred_va_after, pred_va_before, other_learned))
            # Measure forgetting on all previously-edited channels!
            for prev_c, prev_vec in prev_snapshots.items():
                prev_edit_drifts.append(float((pred_tr_after[:, prev_c] - prev_vec).pow(2).mean().item()))
            prev_snapshots[c] = pred_tr_after[:, c].clone()

    with torch.no_grad():
        pred_tr_end = model(x_tr)
        pred_va_end = model(x_va)
        cum_untouched_tr = (
            float((pred_tr_end.index_select(1, untouched_idx) - pred_tr_orig.index_select(1, untouched_idx)).pow(2).mean().item())
            if len(untouched) > 0
            else 0.0
        )
        cum_untouched_va = (
            float((pred_va_end.index_select(1, untouched_idx) - pred_va_orig.index_select(1, untouched_idx)).pow(2).mean().item())
            if len(untouched) > 0
            else 0.0
        )
        untouched_learned = [j for j in untouched if j in {int(s) for s in learned_slots}]
        cum_learned_tr = _channel_drift(pred_tr_end, pred_tr_orig, untouched_learned)
        cum_learned_va = _channel_drift(pred_va_end, pred_va_orig, untouched_learned)

    def _avg(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    return SharedEditResult(
        model_kind=model_kind,
        optimizer=optimizer_kind,
        edit_kind="compat_seq3",
        num_trainable_params=sum(int(p.numel()) for p in trainable_params),
        target_mse_init=_avg(step_inits),
        target_mse_final=_avg(step_finals),
        target_adapt_ratio=_avg(adapt_ratios),
        other_channels_forgetting_mse=_avg(step_other_tr),
        other_channels_val_forgetting_mse=_avg(step_other_va),
        same_channel_outside_mse=_avg(step_same_out),
        prev_edited_forgetting_mse=_avg(prev_edit_drifts),
        cumulative_untouched5_mse=cum_untouched_tr,
        cumulative_untouched5_val_mse=cum_untouched_va,
        other_learned_forgetting_mse=_avg(step_learned_tr) if step_learned_tr else None,
        other_learned_val_forgetting_mse=_avg(step_learned_va) if step_learned_va else None,
        cumulative_untouched_learned_mse=cum_learned_tr,
        cumulative_untouched_learned_val_mse=cum_learned_va,
    )


def _run_incompat_entangled_edit(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    edit4_slots: Sequence[int],
    orth_mix_q: torch.Tensor,  # (4, 4) random orthogonal matrix mixing 4 concepts!
    mask_ent: torch.Tensor,  # (N_tr,) cross-axis XOR region
    target_mix_4: torch.Tensor,  # (N_tr, 4) entangled XOR target in rotated 4-concept basis
    *,
    model_kind: str,
    optimizer_kind: Literal["adam", "sgd"],
    steps: int,
    lr: float,
    grad_clip_norm: float = 5.0,
    learned_slots: Sequence[int] = (),
) -> SharedEditResult:
    """Incompatible entangled 4-concept random orthogonal + XOR control edit."""
    dev = trainable_params[0].device
    x_tr = x_train.detach().to(device=dev, dtype=torch.float32).clone()
    x_va = x_val.detach().to(device=dev, dtype=torch.float32).clone()
    m_dev = mask_ent.detach().to(device=dev, dtype=torch.float32).unsqueeze(1).clone()  # (N_tr, 1)
    inv_m = 1.0 - m_dev
    q_dev = orth_mix_q.detach().to(device=dev, dtype=torch.float32).clone()
    y_tgt_mix = target_mix_4.detach().to(device=dev, dtype=torch.float32).clone()
    m_sum = float(m_dev.sum().item())
    inv_sum = float(inv_m.sum().item())

    edit_idx = torch.tensor([int(s) for s in edit4_slots], dtype=torch.long, device=dev)
    with torch.no_grad():
        pred_tr_0 = model(x_tr).detach().clone()
        pred_va_0 = model(x_va).detach().clone()
        num_c = int(pred_tr_0.shape[1])
        untouched_idx = torch.tensor(
            [j for j in range(num_c) if j not in set(int(s) for s in edit4_slots)],
            dtype=torch.long,
            device=dev,
        )
        mix_0 = pred_tr_0.index_select(1, edit_idx) @ q_dev
        mse_init = float((((mix_0 - y_tgt_mix) ** 2) * m_dev).sum().item() / max(1.0, m_sum * 4.0))

    opt: torch.optim.Optimizer = (
        torch.optim.Adam(trainable_params, lr=float(lr))
        if optimizer_kind == "adam"
        else torch.optim.SGD(trainable_params, lr=float(lr))
    )
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        pred = model(x_tr)
        mix_p = pred.index_select(1, edit_idx) @ q_dev
        loss = (((mix_p - y_tgt_mix) ** 2) * m_dev).sum() / max(1.0, m_sum * 4.0)
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
        opt.step()

    with torch.no_grad():
        pred_tr_1 = model(x_tr)
        pred_va_1 = model(x_va)
        mix_1 = pred_tr_1.index_select(1, edit_idx) @ q_dev
        mse_final = float((((mix_1 - y_tgt_mix) ** 2) * m_dev).sum().item() / max(1.0, m_sum * 4.0))
        # Outside-mask drift on the 4 entangled edited channels (shows structural damage on XOR!)
        outside_4 = float(
            (((pred_tr_1.index_select(1, edit_idx) - pred_tr_0.index_select(1, edit_idx)) ** 2) * inv_m).sum().item()
            / max(1.0, inv_sum * 4.0)
        )
        # Drift on the untouched channels (both train and unseen WikiText val!)
        if int(untouched_idx.numel()) > 0:
            untouched_tr = float(
                (pred_tr_1.index_select(1, untouched_idx) - pred_tr_0.index_select(1, untouched_idx)).pow(2).mean().item()
            )
            untouched_va = float(
                (pred_va_1.index_select(1, untouched_idx) - pred_va_0.index_select(1, untouched_idx)).pow(2).mean().item()
            )
        else:
            untouched_tr = 0.0
            untouched_va = 0.0
        untouched_learned = [j for j in learned_slots if j not in {int(s) for s in edit4_slots}]
        learned_tr = _channel_drift(pred_tr_1, pred_tr_0, untouched_learned)
        learned_va = _channel_drift(pred_va_1, pred_va_0, untouched_learned)

    return SharedEditResult(
        model_kind=model_kind,
        optimizer=optimizer_kind,
        edit_kind="incompat_entangled",
        num_trainable_params=sum(int(p.numel()) for p in trainable_params),
        target_mse_init=mse_init,
        target_mse_final=mse_final,
        target_adapt_ratio=float(mse_final / max(mse_init, 1e-12)),
        other_channels_forgetting_mse=untouched_tr,
        other_channels_val_forgetting_mse=untouched_va,
        same_channel_outside_mse=outside_4,
        other_learned_forgetting_mse=learned_tr,
        other_learned_val_forgetting_mse=learned_va,
    )


@dataclass
class SharedBridgeEdits:
    """Concept channels, masks and targets of the three edit protocols on one seed.

    A target is relative to the output of the network that is edited, so there is one set for the evolved
    router and its three dense copies (``efe``) and one for the direct multi-task network (``dir``).
    """

    learned_r2_min: float
    learned: list[int]  # channels that both evolved routers have learned
    edit3_slots: list[int]
    masks3: list[torch.Tensor]
    yedits3_efe: list[torch.Tensor]
    yedits3_dir: list[torch.Tensor]
    edit4_slots: list[int]
    q_mix: torch.Tensor  # (4, 4)
    mask_ent: torch.Tensor  # (N_tr,)
    target_mix4_efe: torch.Tensor  # (N_tr, 4)
    target_mix4_dir: torch.Tensor  # (N_tr, 4)


def prepare_shared_bridge_edits(
    direct_genome: Genome,
    lay_efe: LayerizedDAG,
    dataset: Track3SeedDataset,
    *,
    seed: int,
    edit_learned_r2_min: float | None = LEARNED_R2_MIN,
    xor_on_learned_channels: bool = False,
) -> SharedBridgeEdits:
    """Choose the edited channels and build masks and targets.

    The concepts of ``compat_single`` and ``compat_seq3`` are chosen among the channels with train ``R^2``
    above ``edit_learned_r2_min`` in both evolved routers; ``None`` chooses them without looking at the fit
    (registered behavior) and reports the learned channels at ``LEARNED_R2_MIN``. ``incompat_entangled``
    takes channels 0 to 3, or with ``xor_on_learned_channels`` the first four learned ones, filled up with the
    first of the others if fewer than four are learned.
    """
    dev = lay_efe.device
    x_tr = dataset.x_train.to(dev)
    with torch.no_grad():
        base_efe_tr = lay_efe(x_tr).detach().cpu()
        dir_ref_model = DifferentiableDAG(direct_genome, output_mode="sigmoid", device=dev)
        base_dir_tr = dir_ref_model(x_tr).detach().cpu()

    # Choose 3 distinct concept channels (preferring Track-2A burst-refined concepts first!)
    learned_r2_min = LEARNED_R2_MIN if edit_learned_r2_min is None else float(edit_learned_r2_min)
    learned = learned_channel_slots([base_efe_tr, base_dir_tr], dataset.y_train.cpu(), learned_r2_min)
    edit3_slots = select_edit_slots(dataset, None if edit_learned_r2_min is None else learned)

    masks3: list[torch.Tensor] = []
    yedits3_efe: list[torch.Tensor] = []
    yedits3_dir: list[torch.Tensor] = []
    for slot in edit3_slots:
        m_c, y_c_efe = _build_concept_edit_mask_and_target(
            dataset.x_train, dataset.y_train, base_efe_tr, dataset.is_evolved_train, slot
        )
        # Same exact mask & localized shift anchored to direct_genome's own baseline for apples-to-apples edit magnitude
        y_c_dir = (0.78 * base_dir_tr[:, slot] + 0.19).clamp(0.02, 0.98)
        masks3.append(m_c)
        yedits3_efe.append(y_c_efe)
        yedits3_dir.append(y_c_dir)

    # Incompatible entangled 4-concept random orthogonal + cross-axis XOR control edit
    edit4_slots = list(range(4))
    if xor_on_learned_channels:
        edit4_slots = (learned + [c for c in range(dataset.num_concepts) if c not in learned])[:4]
    gen_q = torch.Generator(device="cpu").manual_seed(int(seed) + 4099)
    q_orth, _ = torch.linalg.qr(torch.randn((4, 4), generator=gen_q, dtype=torch.float32))
    # Ensure dense orthogonal mixing across all 4 concepts (no near-identity permutation)
    had = torch.tensor(
        [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]],
        dtype=torch.float32,
    ) * 0.5
    q_mix = had @ q_orth  # strictly orthogonal AND fully dense across all 4 concepts!
    ax0 = dataset.x_train[:, edit4_slots[0]]
    ax1 = dataset.x_train[:, edit4_slots[1]]
    ax2 = dataset.x_train[:, edit4_slots[2]]
    ax3 = dataset.x_train[:, edit4_slots[3]]
    mask_ent = ((ax0 * ax1) > 0.0).float()
    if float(mask_ent.mean().item()) < 0.20 or float(mask_ent.mean().item()) > 0.80:
        mask_ent = (((ax0 - ax0.median()) * (ax1 - ax1.median())) > 0.0).float()
    parity = torch.where((ax2 * ax3) >= 0.0, torch.ones_like(ax0), -torch.ones_like(ax0))
    shift_vec = torch.tensor([0.22, -0.22, 0.22, -0.22], dtype=torch.float32).unsqueeze(0)
    return SharedBridgeEdits(
        learned_r2_min=learned_r2_min,
        learned=learned,
        edit3_slots=edit3_slots,
        masks3=masks3,
        yedits3_efe=yedits3_efe,
        yedits3_dir=yedits3_dir,
        edit4_slots=edit4_slots,
        q_mix=q_mix,
        mask_ent=mask_ent,
        target_mix4_efe=(base_efe_tr[:, edit4_slots] @ q_mix) + parity.unsqueeze(1) * shift_vec,
        target_mix4_dir=(base_dir_tr[:, edit4_slots] @ q_mix) + parity.unsqueeze(1) * shift_vec,
    )


def run_shared_bridge_forgetting_suite(
    efe_genome: Genome,
    direct_genome: Genome,
    lay_efe: LayerizedDAG,
    dense_sgd_twin: LayerizedDAG,
    dense_lora_twin: SharedDenseMLPTwin,
    dataset: Track3SeedDataset,
    *,
    steps_single: int = 120,
    steps_seq3: int = 100,
    lr_adam: float = 5e-3,
    lr_sgd: float = 8e-2,
    lr_lora_adam: float = 8e-3,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    seed: int = 42,
    edit_learned_r2_min: float | None = LEARNED_R2_MIN,
    xor_on_learned_channels: bool = False,
) -> dict[str, Any]:
    """Run full 5-model x 2-optimizer x 3-protocol true shared-weight UFR+X suite.

    ``edit_learned_r2_min`` and ``xor_on_learned_channels`` choose the edited channels, see
    :func:`prepare_shared_bridge_edits`.
    """
    dev = lay_efe.device
    x_tr = dataset.x_train.to(dev)
    x_va = dataset.x_val.to(dev)

    ed = prepare_shared_bridge_edits(
        direct_genome,
        lay_efe,
        dataset,
        seed=seed,
        edit_learned_r2_min=edit_learned_r2_min,
        xor_on_learned_channels=xor_on_learned_channels,
    )
    learned, edit3_slots, edit4_slots = ed.learned, ed.edit3_slots, ed.edit4_slots
    c1 = edit3_slots[0]

    # Verify Rank-4 LoRA initial bit-exact equivalence before editing
    lora_check, _ = dense_lora_twin.wrap_with_lora(rank=lora_rank, alpha=lora_alpha, seed=seed)
    with torch.no_grad():
        lora_init_diff = float((dense_lora_twin(x_tr) - lora_check(x_tr)).abs().max().item())
        if lora_init_diff > 1e-6:
            raise AssertionError(f"LoRA initial zero-drift violated: max|Delta| = {lora_init_diff:.3e}")

    def _build_models(opt_kind: Literal["adam", "sgd"]) -> list[tuple[str, nn.Module, list[nn.Parameter], float]]:
        lr_std = float(lr_adam if opt_kind == "adam" else lr_sgd)
        lr_lora = float(lr_lora_adam if opt_kind == "adam" else lr_sgd)
        efe_sp = DifferentiableDAG(efe_genome, output_mode="sigmoid", device=dev)
        ufr_x = lay_efe.clone_model()
        sgd_tw = dense_sgd_twin.clone_model()
        lora_tw, lora_params = dense_lora_twin.wrap_with_lora(
            rank=lora_rank, alpha=lora_alpha, seed=seed + 77
        )
        dir_sp = DifferentiableDAG(direct_genome, output_mode="sigmoid", device=dev)
        return [
            ("efe_sparse_dag", efe_sp, list(efe_sp.parameters()), lr_std),
            ("dense_ufr_plus_x", ufr_x, list(ufr_x.parameters()), lr_std),
            ("dense_sgd_twin", sgd_tw, list(sgd_tw.parameters()), lr_std),
            ("dense_lora_twin", lora_tw, lora_params, lr_lora),
            ("direct_neat_sparse", dir_sp, list(dir_sp.parameters()), lr_std),
        ]

    results: dict[str, dict[str, Any]] = {}
    for opt_kind in ("adam", "sgd"):
        # 1. Single-step localized concept edit
        for m_kind, model, params, lr in _build_models(opt_kind):
            y_ed1 = ed.yedits3_dir[0] if m_kind == "direct_neat_sparse" else ed.yedits3_efe[0]
            res = _run_compat_single_edit(
                model,
                params,
                x_tr,
                x_va,
                c1,
                ed.masks3[0],
                y_ed1,
                model_kind=m_kind,
                optimizer_kind=opt_kind,
                steps=steps_single,
                lr=lr,
                learned_slots=learned,
            )
            results[f"compat_single_{opt_kind}_{m_kind}"] = res.to_dict()

        # 2. Sequential 3-step localized concept edit
        for m_kind, model, params, lr in _build_models(opt_kind):
            y_ed3 = ed.yedits3_dir if m_kind == "direct_neat_sparse" else ed.yedits3_efe
            res3 = _run_compat_seq3_edit(
                model,
                params,
                x_tr,
                x_va,
                edit3_slots,
                ed.masks3,
                y_ed3,
                model_kind=m_kind,
                optimizer_kind=opt_kind,
                steps_per_edit=steps_seq3,
                lr=lr,
                learned_slots=learned,
            )
            results[f"compat_seq3_{opt_kind}_{m_kind}"] = res3.to_dict()

        # 3. Incompatible entangled 4-concept orthogonal XOR control edit
        for m_kind, model, params, lr in _build_models(opt_kind):
            t_mix = ed.target_mix4_dir if m_kind == "direct_neat_sparse" else ed.target_mix4_efe
            res_inc = _run_incompat_entangled_edit(
                model,
                params,
                x_tr,
                x_va,
                edit4_slots,
                ed.q_mix,
                ed.mask_ent,
                t_mix,
                model_kind=m_kind,
                optimizer_kind=opt_kind,
                steps=steps_single,
                lr=lr,
                learned_slots=learned,
            )
            results[f"incompat_entangled_{opt_kind}_{m_kind}"] = res_inc.to_dict()

    return {
        "single_edit_slot": int(c1),
        "single_edit_concept": dataset.concepts[c1].concept_label,
        "seq3_slots": [int(s) for s in edit3_slots],
        "seq3_concepts": [dataset.concepts[s].concept_label for s in edit3_slots],
        "incompat4_slots": edit4_slots,
        "learned_r2_min": ed.learned_r2_min,
        "learned_slots_both_arms": learned,
        "edit_slots_chosen_among_learned": edit_learned_r2_min is not None,  # single and three-step edits
        "unlearned_edit_slots": [int(s) for s in edit3_slots if s not in learned],
        "xor_slots_chosen_among_learned": bool(xor_on_learned_channels),
        "unlearned_incompat4_slots": [int(s) for s in edit4_slots if s not in learned],
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_init_max_diff": float(lora_init_diff),
        "compat_mask_frac": float(ed.masks3[0].mean().item()),
        "incompat_mask_frac": float(ed.mask_ent.mean().item()),
        "results": results,
    }


#: Edits and optimizers of :func:`run_shared_bridge_adaptation_sweep` unless a caller asks for others.
SWEEP_EDITS: dict[str, tuple[str, ...]] = {"compat_single": ("adam", "sgd")}


def run_shared_bridge_adaptation_sweep(
    efe_genome: Genome,
    direct_genome: Genome,
    lay_efe: LayerizedDAG,
    dense_sgd_twin: LayerizedDAG,
    dense_lora_twin: SharedDenseMLPTwin,
    dataset: Track3SeedDataset,
    *,
    lrs_adam: Sequence[float],
    lrs_sgd: Sequence[float],
    step_grid: Sequence[int],
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    seed: int = 42,
    grad_clip_norm: float = 5.0,
    edit_learned_r2_min: float | None = LEARNED_R2_MIN,
    xor_on_learned_channels: bool = False,
    edits: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    r"""Learning-rate by step-count sweep of the shared-weight edits for all five models.

    The edits, their masks and targets, and the five models are those of
    :func:`run_shared_bridge_forgetting_suite` (the LoRA twin trains only its adapters). ``edits`` maps an
    edit kind to its optimizers; the default is the single edit under both. Every model gets the same
    learning-rate grid per optimizer, including LoRA, so arms can be compared at matched target
    adaptation. For ``compat_single`` one run per learning rate is recorded at every step count in
    ``step_grid``; with a constant learning rate this equals separate runs. ``compat_seq3`` and
    ``incompat_entangled`` are run once per learning rate and step count, since a later edit starts where the
    earlier one stopped.

    Recorded per point: the share of the edit learned, $a = 1 - \mathrm{MSE}(t)/\mathrm{MSE}(0)$ on the edit
    mask (for three edits the mean of their shares), and the mean squared change of the output channels
    that the edit does not name, on train (``interference``) and on held-out validation
    (``interference_val``). ``interference_learned`` and ``interference_learned_val`` take only those of these
    channels that both evolved routers have learned, because an output that was never learned is nearly
    constant and hardly moves; ``None`` if there is none. ``compat_seq3`` also has
    ``interference_prev_edited``, the change of the channels edited earlier.
    """
    dev = lay_efe.device
    x_tr = dataset.x_train.to(dev).float()
    x_va = dataset.x_val.to(dev).float()
    kinds = {k: tuple(v) for k, v in (SWEEP_EDITS if edits is None else edits).items()}
    unknown = set(kinds) - {"compat_single", "compat_seq3", "incompat_entangled"}
    if unknown:
        raise ValueError(f"unknown edits {sorted(unknown)}")
    ed = prepare_shared_bridge_edits(
        direct_genome,
        lay_efe,
        dataset,
        seed=seed,
        edit_learned_r2_min=edit_learned_r2_min,
        xor_on_learned_channels=xor_on_learned_channels,
    )
    c1 = int(ed.edit3_slots[0])
    m_dev = ed.masks3[0].to(dev).float()
    m_den = max(1.0, float(m_dev.sum().item()))
    rec_steps = sorted({int(s) for s in step_grid if int(s) >= 1})
    other = [j for j in range(dataset.num_concepts) if j != c1]
    other_learned = [j for j in ed.learned if j != c1]

    def _models() -> list[tuple[str, nn.Module, list[nn.Parameter]]]:
        efe_sp = DifferentiableDAG(efe_genome, output_mode="sigmoid", device=dev)
        ufr_x = lay_efe.clone_model()
        sgd_tw = dense_sgd_twin.clone_model()
        lora_tw, lora_params = dense_lora_twin.wrap_with_lora(rank=lora_rank, alpha=lora_alpha, seed=seed + 77)
        dir_sp = DifferentiableDAG(direct_genome, output_mode="sigmoid", device=dev)
        return [
            ("efe_sparse_dag", efe_sp, list(efe_sp.parameters())),
            ("dense_ufr_plus_x", ufr_x, list(ufr_x.parameters())),
            ("dense_sgd_twin", sgd_tw, list(sgd_tw.parameters())),
            ("dense_lora_twin", lora_tw, lora_params),
            ("direct_neat_sparse", dir_sp, list(dir_sp.parameters())),
        ]

    points: list[dict[str, Any]] = []
    grids = [(opt_kind, float(lr)) for opt_kind, lrs in (("adam", lrs_adam), ("sgd", lrs_sgd)) for lr in lrs]
    for opt_kind, lr in grids:
        if opt_kind not in kinds.get("compat_single", ()):
            continue
        for m_kind, model, params in _models():
            y_tgt = (ed.yedits3_dir if m_kind == "direct_neat_sparse" else ed.yedits3_efe)[0].to(dev).float()
            with torch.no_grad():
                p_tr0 = model(x_tr).detach().clone()  # (N_tr, C)
                p_va0 = model(x_va).detach().clone()  # (N_va, C)
                mse0 = float((((p_tr0[:, c1] - y_tgt) ** 2) * m_dev).sum().item() / m_den)
            opt: torch.optim.Optimizer = (
                torch.optim.Adam(params, lr=lr) if opt_kind == "adam" else torch.optim.SGD(params, lr=lr)
            )
            for step in range(1, (rec_steps[-1] if rec_steps else 0) + 1):
                opt.zero_grad(set_to_none=True)
                loss = (((model(x_tr)[:, c1] - y_tgt) ** 2) * m_dev).sum() / m_den
                loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip_norm)
                opt.step()
                if step in rec_steps:
                    with torch.no_grad():
                        p_tr = model(x_tr)
                        p_va = model(x_va)
                        mse_t = float((((p_tr[:, c1] - y_tgt) ** 2) * m_dev).sum().item() / m_den)
                        points.append(
                            {
                                "edit": "compat_single",
                                "optimizer": opt_kind,
                                "model_kind": m_kind,
                                "lr": lr,
                                "steps": int(step),
                                "target_mse_initial": mse0,
                                "target_mse": mse_t,
                                "adaptation": float(1.0 - mse_t / max(mse0, 1e-12)),
                                "interference": _channel_drift(p_tr, p_tr0, other),
                                "interference_val": _channel_drift(p_va, p_va0, other),
                                "interference_learned": _channel_drift(p_tr, p_tr0, other_learned),
                                "interference_learned_val": _channel_drift(p_va, p_va0, other_learned),
                            }
                        )

    for kind in ("compat_seq3", "incompat_entangled"):
        for opt_kind, lr in grids:
            if opt_kind not in kinds.get(kind, ()):
                continue
            for steps in rec_steps:
                for m_kind, model, params in _models():
                    is_dir = m_kind == "direct_neat_sparse"
                    common = {"model_kind": m_kind, "optimizer_kind": opt_kind, "lr": lr, "grad_clip_norm": grad_clip_norm, "learned_slots": ed.learned}
                    if kind == "compat_seq3":
                        res = _run_compat_seq3_edit(
                            model, params, x_tr, x_va, ed.edit3_slots, ed.masks3, ed.yedits3_dir if is_dir else ed.yedits3_efe,
                            steps_per_edit=steps, **common,
                        )
                        drift = {
                            "interference": res.cumulative_untouched5_mse,
                            "interference_val": res.cumulative_untouched5_val_mse,
                            "interference_learned": res.cumulative_untouched_learned_mse,
                            "interference_learned_val": res.cumulative_untouched_learned_val_mse,
                            "interference_prev_edited": res.prev_edited_forgetting_mse,
                        }
                    else:
                        res = _run_incompat_entangled_edit(
                            model, params, x_tr, x_va, ed.edit4_slots, ed.q_mix, ed.mask_ent,
                            ed.target_mix4_dir if is_dir else ed.target_mix4_efe, steps=steps, **common,
                        )
                        drift = {
                            "interference": res.other_channels_forgetting_mse,
                            "interference_val": res.other_channels_val_forgetting_mse,
                            "interference_learned": res.other_learned_forgetting_mse,
                            "interference_learned_val": res.other_learned_val_forgetting_mse,
                        }
                    points.append(
                        {
                            "edit": kind,
                            "optimizer": opt_kind,
                            "model_kind": m_kind,
                            "lr": lr,
                            "steps": int(steps),
                            "target_mse_initial": res.target_mse_init,
                            "target_mse": res.target_mse_final,
                            "adaptation": float(1.0 - res.target_adapt_ratio),
                            **drift,
                        }
                    )
    return {
        "single_edit_slot": c1,
        "seq3_slots": [int(s) for s in ed.edit3_slots],
        "incompat4_slots": [int(s) for s in ed.edit4_slots],
        "learned_r2_min": ed.learned_r2_min,
        "learned_slots_both_arms": list(ed.learned),
        "edits": {k: list(v) for k, v in kinds.items()},
        "lrs_adam": [float(x) for x in lrs_adam],
        "lrs_sgd": [float(x) for x in lrs_sgd],
        "step_grid": rec_steps,
        "points": points,
    }


__all__ = [
    "LEARNED_R2_MIN",
    "RouterModularityReport",
    "SharedBridgeEdits",
    "SharedDenseMLPTwin",
    "SharedEditResult",
    "Track3ConceptSpec",
    "Track3EvolutionConfig",
    "Track3EvolutionResult",
    "Track3SeedDataset",
    "analyze_router_modularity_and_maps",
    "build_behavioral_parity_twins",
    "build_seed_bridge_dataset",
    "compute_functional_jacobian_modularity",
    "compute_genome_reachability_matrix",
    "compute_per_concept_r2",
    "create_initial_shared_router_genome",
    "extract_or_load_track3_corpus_cache",
    "learned_channel_slots",
    "make_synthetic_bridge_dataset",
    "mutate_shared_router_genome",
    "outputs_without_input_path",
    "prepare_shared_bridge_edits",
    "run_shared_bridge_adaptation_sweep",
    "run_shared_bridge_forgetting_suite",
    "run_shared_router_evolution",
    "select_edit_slots",
]

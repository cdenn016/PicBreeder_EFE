"""Phase 9: Semantic Emergence, Goal-Free Active Inference Priors & UFR/FER Audit.

Implements:
1. Frozen CLIP (``openai/clip-vit-base-patch32``) semantic concept bank scoring:
   - 24 concrete recognizable object prompts (including ``"a drawing of a skull"``)
   - 6 abstract / non-object control prompts
   - Objectness Margin:
         margin(o) = max_{k in obj} cos(z_clip(o), t_k) - max_{a in abs} cos(z_clip(o), t_a)
   - Smooth target-free log-sum-exp pragmatic prior utility (tau = 20.0):
         u_broad(o) = tau^-1 log((1/K) sum_k exp(tau cos(z_clip(o), t_k)))
                    - tau^-1 log((1/A) sum_a exp(tau cos(z_clip(o), t_a)))
2. Lightweight custom ``BaseObserver`` subclasses (zero edits to core ``observer/``):
   - ``BroadSemanticEfeObserver`` (Regime 2): Full Active Inference combining
     exact multi-scale RFF-BLR epistemic BALD in DINOv2 space with the broad,
     goal-free CLIP pragmatic prior:
         -G_t(o_i) = zscore(I_t^{DINOv2}(o_i; theta)) + lambda_prag * zscore(u_broad(o_i))
   - ``FixedGoalClipObserver`` (Regime 3): Pure fixed-goal objective-driven search
     maximizing ``cos(z_clip(o_i), t_target)`` (e.g. ``"a drawing of a skull"``)
     with ``lambda_epistemic = 0``.
3. Pure-epistemic archive auditing helpers and Kumar-exact UFR vs. FER internal
   representation auditing via Phase 8 ``LayerizedCPPN``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.device import cuda_has_native_bf16
from efe_picbreeder.diagnostics.layerize import (
    LayerColumnSweepReport,
    LayerMapsAndPCAReport,
    LayerizedCPPN,
    extract_layer_maps_and_pca,
    float32_render_sensitivity,
    run_layer_column_sweeps,
)
from efe_picbreeder.diagnostics.selector_ufr import LAYERIZE_ROUNDOFF_FACTOR
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.observer.base import BaseObserver, ObserverScores
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.semantic_efe import _extract_dino_subbatch, zscore_1d

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# 1. Recognizable Object & Abstract Control Prompt Bank
# ---------------------------------------------------------------------------

OBJECT_PROMPTS: tuple[str, ...] = (
    "a drawing of a skull",
    "a butterfly",
    "an apple",
    "a human face",
    "an alien face",
    "an eye",
    "a flower",
    "a bird",
    "a car",
    "a spaceship",
    "a fish",
    "a beetle",
    "a mask",
    "a moth",
    "a tree",
    "a mushroom",
    "a jellyfish",
    "a cat face",
    "a heart shape",
    "a sun",
    "a leaf",
    "a spiral seashell",
    "a spider",
    "a crown",
)

OBJECT_SHORT_LABELS: tuple[str, ...] = (
    "skull",
    "butterfly",
    "apple",
    "human face",
    "alien face",
    "eye",
    "flower",
    "bird",
    "car",
    "spaceship",
    "fish",
    "beetle",
    "mask",
    "moth",
    "tree",
    "mushroom",
    "jellyfish",
    "cat face",
    "heart",
    "sun",
    "leaf",
    "seashell",
    "spider",
    "crown",
)

ABSTRACT_PROMPTS: tuple[str, ...] = (
    "abstract colorful stripes",
    "a smooth color gradient",
    "random visual static noise",
    "blurry abstract texture",
    "a checkerboard pattern",
    "a solid blank color",
)

ABSTRACT_SHORT_LABELS: tuple[str, ...] = (
    "stripes",
    "gradient",
    "static noise",
    "blurry texture",
    "checkerboard",
    "solid blank",
)

SKULL_PROMPT = "a drawing of a skull"


def compute_broad_pragmatic_utility(
    z_clip: torch.Tensor,
    object_text_embeds: torch.Tensor,
    abstract_text_embeds: torch.Tensor,
    tau: float = 20.0,
) -> dict[str, torch.Tensor]:
    """Compute exact CLIP object/abstract cosine similarities, Objectness Margin, and ``u_broad``.

    Args:
        z_clip: ``(B, D)`` CLIP image embeddings (L2-normalized internally).
        object_text_embeds: ``(K, D)`` L2-normalized text embeddings for recognizable objects.
        abstract_text_embeds: ``(A, D)`` L2-normalized text embeddings for abstract controls.
        tau: Softmax inverse temperature for smooth log-sum-exp pragmatic prior (default 20.0).

    Returns:
        Dictionary of tensors on the same device as ``z_clip``:
        ``obj_sims``, ``abs_sims``, ``max_obj_sim``, ``best_obj_idx``,
        ``max_abs_sim``, ``best_abs_idx``, ``objectness_margin``, ``u_broad``.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    z = F.normalize(z_clip.float(), p=2, dim=-1, eps=1e-12)
    t_obj = F.normalize(
        object_text_embeds.to(device=z.device, dtype=torch.float32), p=2, dim=-1, eps=1e-12
    )
    t_abs = F.normalize(
        abstract_text_embeds.to(device=z.device, dtype=torch.float32), p=2, dim=-1, eps=1e-12
    )

    k_obj = int(t_obj.shape[0])
    a_abs = int(t_abs.shape[0])
    if k_obj < 1 or a_abs < 1:
        raise ValueError("Both object_text_embeds and abstract_text_embeds must be non-empty.")

    obj_sims = z @ t_obj.T  # (B, K)
    abs_sims = z @ t_abs.T  # (B, A)

    max_obj_sim, best_obj_idx = obj_sims.max(dim=-1)
    max_abs_sim, best_abs_idx = abs_sims.max(dim=-1)
    objectness_margin = max_obj_sim - max_abs_sim

    # Smooth target-free log-sum-exp pragmatic prior over all K concepts contrasted vs. A abstract controls:
    # u_broad(o) = tau^-1 log((1/K) sum_k exp(tau cos(z, t_k))) - tau^-1 log((1/A) sum_a exp(tau cos(z, t_a)))
    lse_obj = (torch.logsumexp(tau * obj_sims, dim=-1) - math.log(k_obj)) / tau
    lse_abs = (torch.logsumexp(tau * abs_sims, dim=-1) - math.log(a_abs)) / tau
    u_broad = lse_obj - lse_abs

    return {
        "obj_sims": obj_sims,
        "abs_sims": abs_sims,
        "max_obj_sim": max_obj_sim,
        "best_obj_idx": best_obj_idx,
        "max_abs_sim": max_abs_sim,
        "best_abs_idx": best_abs_idx,
        "objectness_margin": objectness_margin,
        "u_broad": u_broad,
    }


@dataclass
class SemanticScoreBatch:
    """Structured semantic audit outputs for a batch of rendered images."""

    clip_embeddings: torch.Tensor
    obj_sims: torch.Tensor
    abs_sims: torch.Tensor
    max_obj_sim: torch.Tensor
    best_obj_idx: torch.Tensor
    max_abs_sim: torch.Tensor
    best_abs_idx: torch.Tensor
    objectness_margin: torch.Tensor
    u_broad: torch.Tensor
    skull_sim: torch.Tensor
    best_obj_prompts: list[str]
    best_obj_short_labels: list[str]
    best_abs_prompts: list[str]

    def __len__(self) -> int:
        return int(self.objectness_margin.shape[0])

    def summarize(self) -> dict[str, Any]:
        """Return aggregate recognizability summary statistics for this batch."""
        n = len(self)
        if n == 0:
            return {
                "count": 0,
                "mean_margin": 0.0,
                "median_margin": 0.0,
                "max_margin": 0.0,
                "positive_margin_frac": 0.0,
                "mean_skull_sim": 0.0,
                "max_skull_sim": 0.0,
                "mean_max_obj_sim": 0.0,
                "mean_max_abs_sim": 0.0,
                "mean_u_broad": 0.0,
                "distinct_concepts_all": 0,
                "distinct_concepts_positive": 0,
                "concept_counts_all": {},
                "concept_counts_positive": {},
            }

        margin = self.objectness_margin.detach().float().cpu()
        skull = self.skull_sim.detach().float().cpu()
        max_obj = self.max_obj_sim.detach().float().cpu()
        max_abs = self.max_abs_sim.detach().float().cpu()
        u_b = self.u_broad.detach().float().cpu()
        pos_mask = margin > 0.0

        counts_all: dict[str, int] = {}
        counts_pos: dict[str, int] = {}
        for idx, lbl in enumerate(self.best_obj_short_labels):
            counts_all[lbl] = counts_all.get(lbl, 0) + 1
            if bool(pos_mask[idx].item()):
                counts_pos[lbl] = counts_pos.get(lbl, 0) + 1

        return {
            "count": n,
            "mean_margin": float(margin.mean().item()),
            "median_margin": float(margin.quantile(0.5).item()),
            "max_margin": float(margin.max().item()),
            "positive_margin_frac": float(pos_mask.float().mean().item()),
            "mean_skull_sim": float(skull.mean().item()),
            "max_skull_sim": float(skull.max().item()),
            "mean_max_obj_sim": float(max_obj.mean().item()),
            "mean_max_abs_sim": float(max_abs.mean().item()),
            "mean_u_broad": float(u_b.mean().item()),
            "distinct_concepts_all": len(counts_all),
            "distinct_concepts_positive": len(counts_pos),
            "concept_counts_all": dict(sorted(counts_all.items(), key=lambda kv: (-kv[1], kv[0]))),
            "concept_counts_positive": dict(sorted(counts_pos.items(), key=lambda kv: (-kv[1], kv[0]))),
        }


class CLIPSemanticScorer(BaseEncoder):
    """Frozen CLIP image+text scorer (also usable directly as a ``BaseEncoder``).

    Loads ``openai/clip-vit-base-patch32`` via ``transformers.CLIPModel`` +
    ``CLIPProcessor`` once, precomputes L2-normalized text prototypes for all
    24 object prompts and 6 abstract control prompts, and exposes fast batched
    image encoding (with optional Zen 5 CPU BF16 autocast) plus semantic scoring.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: torch.device | str = "cpu",
        use_amp_bf16: bool = True,
        cpu_bf16: bool = True,
        object_prompts: Sequence[str] = OBJECT_PROMPTS,
        object_short_labels: Sequence[str] = OBJECT_SHORT_LABELS,
        abstract_prompts: Sequence[str] = ABSTRACT_PROMPTS,
        skull_prompt: str = SKULL_PROMPT,
        tau: float = 20.0,
    ) -> None:
        from contextlib import nullcontext
        from transformers import CLIPModel, CLIPProcessor

        self._nullcontext = nullcontext
        self.model_name = model_name
        self.device = torch.device(device)
        self.use_amp_bf16 = bool(use_amp_bf16)
        self.cpu_bf16 = bool(cpu_bf16)
        self.tau = float(tau)

        self.object_prompts = tuple(object_prompts)
        self.object_short_labels = (
            tuple(object_short_labels)
            if len(object_short_labels) == len(self.object_prompts)
            else tuple(self.object_prompts)
        )
        self.abstract_prompts = tuple(abstract_prompts)
        self.skull_prompt = str(skull_prompt)

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

        self.dim = int(self.model.config.projection_dim)
        self.image_size = int(getattr(self.model.config.vision_config, "image_size", 224))
        self._mean = torch.tensor(_CLIP_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_CLIP_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

        # Precompute frozen text prototypes on S^{511}
        self.object_text_embeds = self.encode_texts(self.object_prompts).detach().cpu()
        self.abstract_text_embeds = self.encode_texts(self.abstract_prompts).detach().cpu()
        if self.skull_prompt in self.object_prompts:
            self.skull_idx = self.object_prompts.index(self.skull_prompt)
            self.skull_text_embed = self.object_text_embeds[self.skull_idx].clone()
        else:
            self.skull_idx = -1
            self.skull_text_embed = self.encode_texts([self.skull_prompt])[0].detach().cpu()
        if self.device.type == "cuda":  # the prompts are encoded; the text tower need not stay on the GPU
            self.model.text_model.to("cpu")
            self.model.text_projection.to("cpu")

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode text prompts into L2-normalized CLIP text embeddings ``(K, 512)``."""
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
        device = next(self.model.text_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = self.model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.text_embeds if hasattr(feats, "text_embeds") else feats.pooler_output
        return F.normalize(feats.float(), p=2, dim=-1, eps=1e-12)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` RGB images in ``[0, 1]`` to ``(B, 512)`` on ``S^{511}``."""
        x = images.to(device=self.device, dtype=torch.float32)
        _, _, h, w = x.shape
        if h != self.image_size or w != self.image_size:
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        pixel_values = (x - self._mean) / self._std

        if self.device.type == "cuda" and self.use_amp_bf16:
            dtype = torch.bfloat16 if cuda_has_native_bf16() else torch.float16
            amp_ctx = torch.amp.autocast("cuda", dtype=dtype)
        elif self.device.type == "cpu" and self.cpu_bf16:
            amp_ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16)
        else:
            amp_ctx = self._nullcontext()

        with amp_ctx:
            feats = self.model.get_image_features(pixel_values=pixel_values)
            if not isinstance(feats, torch.Tensor):
                feats = feats.image_embeds if hasattr(feats, "image_embeds") else feats.pooler_output

        return F.normalize(feats.float(), p=2, dim=-1, eps=1e-12)

    @torch.no_grad()
    def score_embeddings(
        self,
        clip_embeddings: torch.Tensor,
        tau: float | None = None,
    ) -> SemanticScoreBatch:
        """Score precomputed L2-normalized CLIP image embeddings against the prompt bank."""
        tau_val = self.tau if tau is None else float(tau)
        z_cpu = F.normalize(clip_embeddings.detach().float().cpu(), p=2, dim=-1, eps=1e-12)
        out = compute_broad_pragmatic_utility(
            z_clip=z_cpu,
            object_text_embeds=self.object_text_embeds,
            abstract_text_embeds=self.abstract_text_embeds,
            tau=tau_val,
        )
        if self.skull_idx >= 0:
            skull_sim = out["obj_sims"][:, self.skull_idx]
        else:
            skull_sim = z_cpu @ self.skull_text_embed

        best_obj_idx_list = out["best_obj_idx"].tolist()
        best_abs_idx_list = out["best_abs_idx"].tolist()
        return SemanticScoreBatch(
            clip_embeddings=z_cpu,
            obj_sims=out["obj_sims"],
            abs_sims=out["abs_sims"],
            max_obj_sim=out["max_obj_sim"],
            best_obj_idx=out["best_obj_idx"],
            max_abs_sim=out["max_abs_sim"],
            best_abs_idx=out["best_abs_idx"],
            objectness_margin=out["objectness_margin"],
            u_broad=out["u_broad"],
            skull_sim=skull_sim,
            best_obj_prompts=[self.object_prompts[i] for i in best_obj_idx_list],
            best_obj_short_labels=[self.object_short_labels[i] for i in best_obj_idx_list],
            best_abs_prompts=[self.abstract_prompts[i] for i in best_abs_idx_list],
        )

    @torch.no_grad()
    def score_images(
        self,
        images: torch.Tensor,
        batch_size: int = 48,
        tau: float | None = None,
    ) -> SemanticScoreBatch:
        """Encode and semantically score a batch of ``(N, 3, H, W)`` RGB images in ``[0, 1]``."""
        n = int(images.shape[0])
        if n == 0:
            empty_z = torch.empty((0, self.dim), dtype=torch.float32)
            return self.score_embeddings(empty_z, tau=tau)

        embs: list[torch.Tensor] = []
        for start in range(0, n, max(1, int(batch_size))):
            chunk = images[start : start + batch_size]
            embs.append(self.encode(chunk).detach().cpu())
        z_all = torch.cat(embs, dim=0)
        return self.score_embeddings(z_all, tau=tau)


# ---------------------------------------------------------------------------
# 2. Custom BaseObserver Subclasses for Regime 2 & Regime 3
# ---------------------------------------------------------------------------


def _extract_clip_embeddings(batch: EncodedBatch, dino_dim: int, clip_dim: int) -> torch.Tensor:
    """Slice exact L2-normalized CLIP embeddings from a concatenated ``[z_dino; z_clip]`` batch."""
    return F.normalize(
        batch.embeddings[:, dino_dim : dino_dim + clip_dim].float(), p=2, dim=-1, eps=1e-12
    )


class BroadSemanticEfeObserver(BaseObserver):
    """Regime 2: Broad Goal-Free Semantic EFE Observer (Full Active Inference).

    Combines exact Multi-Scale RFF-BLR epistemic BALD in DINOv2 space with a
    broad, target-free log-sum-exp CLIP pragmatic prior over recognizable objects
    contrasted against abstract controls:

        -G_t(o_i) = tilde_I_t^{DINOv2}(o_i; theta) + lambda_prag * tilde_u_broad(o_i)

    Expects ``EncodedBatch`` produced by ``MultiBackboneEncoder`` (concatenated
    ``[z_dino / sqrt(2) ; z_clip / sqrt(2)]`` of total dimension ``dino_dim + clip_dim``).
    Posterior updates strictly update the DINOv2 ``RffBlrObserver`` so BALD
    repels revisiting any already-discovered visual/semantic mode while spatial
    jitter suppresses high-frequency fooling/aliasing.
    """

    def __init__(
        self,
        object_text_embeds: torch.Tensor,
        abstract_text_embeds: torch.Tensor,
        dino_dim: int = 384,
        clip_dim: int = 512,
        lambda_prag: float = 1.0,
        tau: float = 20.0,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 2.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        self.dino_dim = int(dino_dim)
        self.lambda_prag = float(lambda_prag)
        self.tau = float(tau)
        self.device = torch.device(device)

        self.object_text_embeds = F.normalize(
            object_text_embeds.detach().to(device=self.device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-12,
        )
        self.clip_dim = (
            int(self.object_text_embeds.shape[-1])
            if self.object_text_embeds.ndim == 2 and int(self.object_text_embeds.shape[-1]) > 0
            else int(clip_dim)
        )
        self.abstract_text_embeds = F.normalize(
            abstract_text_embeds.detach().to(device=self.device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-12,
        )

        self.rff_observer = RffBlrObserver(
            embed_dim=self.dino_dim,
            num_features=num_features,
            lengthscales=lengthscales,
            prior_precision=prior_precision,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=cholesky_refresh_interval,
            seed=seed,
            device=self.device,
        )

        self._last_stats: dict[str, float] = {}

    @torch.no_grad()
    def preseed(self, trivial_batch: EncodedBatch) -> dict[str, float]:
        """Pre-condition the internal DINOv2 RFF-BLR observer on trivial stimuli."""
        dino_batch = _extract_dino_subbatch(trivial_batch, self.dino_dim)
        return self.rff_observer.preseed(dino_batch)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Compute ``-G_t(o_i) = tilde_I_t^{DINOv2}(o_i; theta) + lambda_prag * tilde_u_broad(o_i)``."""
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype

        dino_batch = _extract_dino_subbatch(batch, self.dino_dim)
        rff_scores = self.rff_observer.score(dino_batch)

        z_clip = _extract_clip_embeddings(batch, self.dino_dim, self.clip_dim)
        prag_out = compute_broad_pragmatic_utility(
            z_clip=z_clip,
            object_text_embeds=self.object_text_embeds,
            abstract_text_embeds=self.abstract_text_embeds,
            tau=self.tau,
        )

        bald_z = zscore_1d(rff_scores.score)
        u_broad = prag_out["u_broad"].detach().float()
        if self.lambda_prag == 0.0:
            neg_efe = bald_z
        else:
            u_broad_z = zscore_1d(u_broad)
            neg_efe = bald_z + self.lambda_prag * u_broad_z

        margin = prag_out["objectness_margin"].detach().float()
        raw_bald_f = rff_scores.score.detach().float()
        fin_bald = raw_bald_f[torch.isfinite(raw_bald_f)]
        self._last_stats = {
            "raw_bald_mean": float(fin_bald.mean().item()) if fin_bald.numel() else 0.0,
            "raw_bald_max": float(fin_bald.max().item()) if fin_bald.numel() else 0.0,
            "u_broad_mean": float(u_broad.mean().item()) if u_broad.numel() else 0.0,
            "u_broad_max": float(u_broad.max().item()) if u_broad.numel() else 0.0,
            "pop_margin_mean": float(margin.mean().item()) if margin.numel() else 0.0,
            "pop_margin_max": float(margin.max().item()) if margin.numel() else 0.0,
        }

        return ObserverScores(
            score=neg_efe.to(device=out_device, dtype=out_dtype),
            epistemic=rff_scores.epistemic.to(device=out_device, dtype=out_dtype),
            aleatoric=rff_scores.aleatoric.to(device=out_device, dtype=out_dtype),
        )

    @torch.no_grad()
    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Update internal DINOv2 RFF-BLR posterior on selected winners."""
        selected, gen = self._resolve_update_args(batch, selected_indices, generation)
        dino_selected = _extract_dino_subbatch(selected, self.dino_dim)
        stats = self.rff_observer.update(dino_selected, selected_indices=None, generation=gen)
        stats.update(self._last_stats)
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "dino_dim": self.dino_dim,
            "clip_dim": self.clip_dim,
            "lambda_prag": self.lambda_prag,
            "tau": self.tau,
            "object_text_embeds": self.object_text_embeds.detach().cpu(),
            "abstract_text_embeds": self.abstract_text_embeds.detach().cpu(),
            "rff_observer": self.rff_observer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.dino_dim = int(state["dino_dim"])
        self.clip_dim = int(state["clip_dim"])
        self.lambda_prag = float(state["lambda_prag"])
        self.tau = float(state["tau"])
        if "object_text_embeds" in state:
            self.object_text_embeds = state["object_text_embeds"].to(
                device=self.device, dtype=torch.float32
            )
        if "abstract_text_embeds" in state:
            self.abstract_text_embeds = state["abstract_text_embeds"].to(
                device=self.device, dtype=torch.float32
            )
        self.rff_observer.load_state_dict(state["rff_observer"])


class FixedGoalClipObserver(BaseObserver):
    """Regime 3: Pure Fixed-Goal Objective Search Observer (``lambda_epistemic = 0``).

    Maximizes exact cosine similarity ``cos(z_clip(o_i), t_target)`` against a
    single fixed text prototype (e.g. ``"a drawing of a skull"``) with zero
    epistemic novelty bonus and no online posterior memory.
    """

    def __init__(
        self,
        target_text_embed: torch.Tensor,
        target_label: str = SKULL_PROMPT,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 2.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.target_label = str(target_label)
        self.sigma0_sq = float(sigma0_sq)
        self.alpha_jit = float(alpha_jit)
        self.device = torch.device(device)
        t = target_text_embed.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        self.target_text_embed = F.normalize(t, p=2, dim=0, eps=1e-12)
        self.num_updates: int = 0
        self._last_stats: dict[str, float] = {}

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Score candidates strictly by raw ``cos(z_clip(o_i), t_target)``."""
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype

        z = F.normalize(
            batch.embeddings.detach().to(device=self.device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-12,
        )
        sims = z @ self.target_text_embed  # (B,)
        epistemic = torch.zeros_like(sims)
        aleatoric = torch.full_like(sims, self.sigma0_sq)
        if batch.jitter_var is not None:
            aleatoric = aleatoric + self.alpha_jit * batch.jitter_var.to(
                device=self.device, dtype=torch.float32
            ).clamp_min(0.0)

        self._last_stats = {
            "goal_sim_mean": float(sims.mean().item()),
            "goal_sim_max": float(sims.max().item()),
        }
        return ObserverScores(
            score=sims.to(device=out_device, dtype=out_dtype),
            epistemic=epistemic.to(device=out_device, dtype=out_dtype),
            aleatoric=aleatoric.to(device=out_device, dtype=out_dtype),
        )

    @torch.no_grad()
    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Stateless fixed-goal objective: records winner goal similarity telemetry only."""
        selected, _ = self._resolve_update_args(batch, selected_indices, generation)
        self.num_updates += 1
        stats = dict(self._last_stats)
        if selected.embeddings.shape[0] > 0:
            z_sel = F.normalize(
                selected.embeddings.detach().to(device=self.device, dtype=torch.float32),
                p=2,
                dim=-1,
                eps=1e-12,
            )
            sel_sims = z_sel @ self.target_text_embed
            stats["winner_goal_sim_mean"] = float(sel_sims.mean().item())
            stats["winner_goal_sim_max"] = float(sel_sims.max().item())
        stats["fixed_goal_updates"] = float(self.num_updates)
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_label": self.target_label,
            "target_text_embed": self.target_text_embed.detach().cpu(),
            "sigma0_sq": self.sigma0_sq,
            "alpha_jit": self.alpha_jit,
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.target_label = str(state["target_label"])
        self.target_text_embed = state["target_text_embed"].to(
            device=self.device, dtype=torch.float32
        )
        self.sigma0_sq = float(state["sigma0_sq"])
        self.alpha_jit = float(state["alpha_jit"])
        self.num_updates = int(state["num_updates"])


# ---------------------------------------------------------------------------
# 3. Kumar-Exact Internal Representation Audit (Phase 8 LayerizedCPPN Reuse)
# ---------------------------------------------------------------------------


@dataclass
class GenomeUFRAudit:
    """Kumar-exact internal UFR vs. FER metrics for a single evolved CPPN genome."""

    genome_id: int
    num_nodes: int
    num_hidden_nodes: int
    num_enabled_conns: int
    max_depth: int
    layer_widths: list[int]
    num_layers: int
    total_hidden_neurons: int
    dense_num_parameters: int
    layerize_max_abs_diff: float
    num_structural_novel: int
    num_novel_maps: int
    novel_map_fraction: float
    num_novel_pca_maps: int
    raw_active_hidden_sym_energy: float
    pca_active_hidden_sym_energy: float
    pca_weighted_hidden_sym_energy: float
    output_sym_energy: float
    col_sweep_num_active: int
    col_sweep_straightness: float
    col_sweep_active_straightness: float
    col_sweep_mid_jitter: float
    col_sweep_active_mid_jitter: float
    col_sweep_min_id_retention: float
    col_sweep_sym_energy: float
    maps_report: LayerMapsAndPCAReport = field(repr=False)
    sweep_report: LayerColumnSweepReport = field(repr=False)
    layerize_fp32_sensitivity: float | None = None  # measured only when the port differs by 1e-4 or more

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "num_nodes": self.num_nodes,
            "num_hidden_nodes": self.num_hidden_nodes,
            "num_enabled_conns": self.num_enabled_conns,
            "max_depth": self.max_depth,
            "layer_widths": self.layer_widths,
            "num_layers": self.num_layers,
            "total_hidden_neurons": self.total_hidden_neurons,
            "dense_num_parameters": self.dense_num_parameters,
            "layerize_max_abs_diff": self.layerize_max_abs_diff,
            "layerize_fp32_sensitivity": self.layerize_fp32_sensitivity,
            "num_structural_novel": self.num_structural_novel,
            "num_novel_maps": self.num_novel_maps,
            "novel_map_fraction": self.novel_map_fraction,
            "num_novel_pca_maps": self.num_novel_pca_maps,
            "raw_active_hidden_sym_energy": self.raw_active_hidden_sym_energy,
            "pca_active_hidden_sym_energy": self.pca_active_hidden_sym_energy,
            "pca_weighted_hidden_sym_energy": self.pca_weighted_hidden_sym_energy,
            "output_sym_energy": self.output_sym_energy,
            "col_sweep_num_active": self.col_sweep_num_active,
            "col_sweep_straightness": self.col_sweep_straightness,
            "col_sweep_active_straightness": self.col_sweep_active_straightness,
            "col_sweep_mid_jitter": self.col_sweep_mid_jitter,
            "col_sweep_active_mid_jitter": self.col_sweep_active_mid_jitter,
            "col_sweep_min_id_retention": self.col_sweep_min_id_retention,
            "col_sweep_sym_energy": self.col_sweep_sym_energy,
        }


@torch.no_grad()
def audit_genome_kumar_ufr(
    genome: Genome,
    renderer: CPPNRenderer,
    dinov2_encoder: BaseEncoder,
    render_size: int = 112,
    num_sweeps: int = 16,
    sweep_steps: int = 17,
    delta_max: float = 1.5,
    jitter_views: int = 1,
    jitter_max_shift_px: float = 1.0,
    seed: int = 42,
) -> GenomeUFRAudit:
    """Run Kumar-exact LayerizedCPPN internal UFR audit on a single evolved genome.

    Computes:
      - Verification of the port: the renders must agree within 1e-4, or, for a genome whose picture
        depends on float32 roundoff, within ``LAYERIZE_ROUNDOFF_FACTOR`` times the change that one-ulp
        weight perturbations cause, the rule of :func:`~efe_picbreeder.diagnostics.selector_ufr.audit_genome_against_twins`
      - NEAT structural complexity (nodes, hidden nodes, enabled edges, depth)
      - Novel Latent Maps (``|rho| <= 0.98`` deduplication)
      - Raw & PCA Hidden Symmetry Energy ``L_sym``
      - Basis-agnostic Layer-Column Sweep Straightness, Mid-Sweep Spatial Jitter,
        Min Identity Retention, and Sweep Symmetry Energy.
    """
    layerized = LayerizedCPPN(genome, renderer)
    max_diff = layerized.verify_equivalence(genome, render_size=render_size, atol=1e-4, strict=False)
    fp32_sensitivity: float | None = None
    if not max_diff < 1e-4:
        fp32_sensitivity = float32_render_sensitivity(genome, renderer, render_size=render_size)
        if not max_diff <= LAYERIZE_ROUNDOFF_FACTOR * fp32_sensitivity:
            raise AssertionError(
                f"LayerizedCPPN equivalence check failed: max_abs_diff={max_diff:.3e} exceeds 1e-4 and "
                f"{LAYERIZE_ROUNDOFF_FACTOR:g} x the float32 one-ulp sensitivity {fp32_sensitivity:.3e}"
            )

    maps_rep = extract_layer_maps_and_pca(
        model=layerized,
        renderer=renderer,
        render_size=render_size,
        corr_threshold=0.98,
    )

    deltas = torch.linspace(-float(delta_max), float(delta_max), steps=int(sweep_steps))
    sweep_rep = run_layer_column_sweeps(
        model=layerized,
        renderer=renderer,
        encoder=dinov2_encoder,
        num_sweeps=num_sweeps,
        deltas=deltas,
        render_size=render_size,
        jitter_views=jitter_views,
        jitter_max_shift_px=jitter_max_shift_px,
        seed=seed,
    )

    return GenomeUFRAudit(
        genome_id=int(genome.genome_id),
        num_nodes=int(genome.num_nodes),
        num_hidden_nodes=len(genome.hidden_ids()),
        num_enabled_conns=int(genome.num_enabled_conns),
        max_depth=int(genome.max_depth),
        layer_widths=list(layerized.layer_widths),
        num_layers=int(layerized.num_layers),
        total_hidden_neurons=int(maps_rep.total_hidden_neurons),
        dense_num_parameters=int(layerized.num_parameters()),
        layerize_max_abs_diff=float(max_diff),
        num_structural_novel=int(maps_rep.num_structural_novel),
        num_novel_maps=int(maps_rep.num_novel_maps),
        novel_map_fraction=float(maps_rep.novel_map_fraction),
        num_novel_pca_maps=int(maps_rep.num_novel_pca_maps),
        raw_active_hidden_sym_energy=float(maps_rep.raw_active_hidden_sym_energy),
        pca_active_hidden_sym_energy=float(maps_rep.pca_active_hidden_sym_energy),
        pca_weighted_hidden_sym_energy=float(maps_rep.pca_weighted_hidden_sym_energy),
        output_sym_energy=float(maps_rep.output_sym_energy),
        col_sweep_num_active=int(sweep_rep.num_active_sweeps),
        col_sweep_straightness=float(sweep_rep.mean_path_straightness),
        col_sweep_active_straightness=float(sweep_rep.active_mean_path_straightness),
        col_sweep_mid_jitter=float(sweep_rep.mean_mid_sweep_jitter),
        col_sweep_active_mid_jitter=float(sweep_rep.active_mean_mid_sweep_jitter),
        col_sweep_min_id_retention=float(sweep_rep.mean_min_identity_retention),
        col_sweep_sym_energy=float(sweep_rep.mean_sweep_sym_energy),
        maps_report=maps_rep,
        sweep_report=sweep_rep,
        layerize_fp32_sensitivity=fp32_sensitivity,
    )


def summarize_ufr_audits(audits: Sequence[GenomeUFRAudit]) -> dict[str, dict[str, float]]:
    """Compute mean and std across a list of ``GenomeUFRAudit`` results."""
    keys = (
        "num_nodes",
        "num_hidden_nodes",
        "num_enabled_conns",
        "max_depth",
        "total_hidden_neurons",
        "dense_num_parameters",
        "num_structural_novel",
        "num_novel_maps",
        "novel_map_fraction",
        "raw_active_hidden_sym_energy",
        "pca_active_hidden_sym_energy",
        "pca_weighted_hidden_sym_energy",
        "output_sym_energy",
        "col_sweep_straightness",
        "col_sweep_active_straightness",
        "col_sweep_mid_jitter",
        "col_sweep_active_mid_jitter",
        "col_sweep_min_id_retention",
        "col_sweep_sym_energy",
    )
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(getattr(a, k)) for a in audits if math.isfinite(float(getattr(a, k)))]
        n_fin = len(vals)
        if n_fin == 0:
            out[k] = {"mean": float("nan"), "std": float("nan")}
        else:
            m = sum(vals) / n_fin
            var = sum((v - m) ** 2 for v in vals) / (n_fin - 1) if n_fin > 1 else 0.0
            out[k] = {"mean": float(m), "std": float(math.sqrt(max(var, 0.0)))}
    return out

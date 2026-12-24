"""Phase 11: Two-Timescale Active Inference ("Opportunistic Exaptation Bursts").

Implements isolated refinement bursts forked from open-ended UFR stepping stones:

1. ``DetailAwareEoTCritic``:
   - Uses frozen CLIP (default ``openai/clip-vit-base-patch16``, ``cpu_bf16=True``)
     with a multi-template detail-aware positive prompt ensemble for a target
     concept ``c`` contrasted against anti-silhouette & anti-shortcut negatives
     (plain dark minimalist silhouette, dim blurry outline on black, vague blob,
     stripes, gradient, noise, solid blank, symmetric kaleidoscope).
   - Evaluates Expectation-Over-Transformations (EoT) across subpixel-shifted
     views (``2`` views when ``jitter_views == 1``, or ``jitter_views`` total
     views including base when ``jitter_views >= 2``) with an ambiguity variance
     penalty ``gamma_amb * u_var`` plus a gentle dark/flat visibility floor
     regularizer that is identically zero on normal well-lit images while
     preventing pitch-black outline collapse.

2. ``ExaptationBurstRunner``:
   - Forks an isolated refinement clade from a stepping-stone ``Genome`` (or from
     random minimal Gen-0 CPPNs when ``stepping_stone=None`` for from-scratch
     controls).
   - Scores each generation via Two-Timescale Active Inference:
         Score(o_i) = lambda_prag * tilde_u_detail_eot(o_i)
                    + lambda_epi  * tilde_I_clade_bald(o_i)
     where ``I_clade_bald`` comes from a fresh clade-local ``RffBlrObserver`` in
     DINOv2 space with spatial-jitter aleatoric suppression so the clade escapes
     local plateaus without repelling detail refinement or permitting aliasing.
   - Preserves top-``elitism`` (default 2) genomes by raw ``u_detail_eot`` every
     generation, guaranteeing monotonic retention of fine-grained visual gains,
     and captures progression snapshots at configurable burst generations
     (default ``(0, 40, 80, 119)``).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.config import CPPNConfig, NEATConfig, SelectionConfig, resolve_device
from efe_picbreeder.cppn import (
    CPPNRenderer,
    Genome,
    InnovationTracker,
    Speciator,
    boltzmann_select,
    create_initial_genome,
    crossover,
    mutate_genome,
)
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.encoder.multi import MultiBackboneEncoder
from efe_picbreeder.engine.runner import make_trivial_stimuli
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.semantic_efe import (
    CLIPTextEncoderCache,
    _extract_clip_view_embeddings,
    _extract_dino_subbatch,
    get_clip_text_encoder_cache,
    zscore_1d,
)

# ---------------------------------------------------------------------------
# Detail-Aware Positive Ensemble & Anti-Silhouette / Anti-Shortcut Negatives
# ---------------------------------------------------------------------------

DETAIL_POSITIVE_TEMPLATES: tuple[str, ...] = (
    "a clear, detailed illustration of a {concept}",
    "a recognizable colorful drawing of a {concept}",
    "a crisp graphic of a {concept} with clear recognizable parts",
    "a {concept}",
)

ANTI_SILHOUETTE_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a plain dark minimalist silhouette",
    "a dim blurry outline on black",
    "a vague abstract blob",
    "abstract colorful stripes",
    "a smooth color gradient",
    "random visual static noise",
    "a solid blank color",
    "a symmetric kaleidoscope pattern",
)


def build_detail_positive_prompts(
    concept: str,
    templates: Sequence[str] = DETAIL_POSITIVE_TEMPLATES,
) -> tuple[str, ...]:
    """Expand a target concept into the detail-aware positive prompt ensemble."""
    clean = str(concept).strip()
    if not clean:
        raise ValueError("target concept must be a non-empty string.")
    return tuple(tmpl.format(concept=clean) for tmpl in templates)


# ---------------------------------------------------------------------------
# Detail-Aware, Anti-Silhouette EoT CLIP Critic
# ---------------------------------------------------------------------------


@dataclass
class DetailCriticOutput:
    """Structured per-candidate scores from ``DetailAwareEoTCritic``."""

    u_detail_eot: torch.Tensor        # (B,) final EoT detail utility (used for elitism & ranking)
    raw_detail_margin: torch.Tensor   # (B,) EoT mean(pos_mean - neg_max) before var & vis reg
    u_var: torch.Tensor               # (B,) across-view variance of detail margin
    visibility_reg: torch.Tensor      # (B,) gentle brightness/contrast floor reg (<= 0)
    pos_sim_mean: torch.Tensor        # (B,) mean cosine similarity across positive templates & views
    neg_sim_max: torch.Tensor         # (B,) mean across views of hardest negative cosine similarity
    hardest_neg_idx: torch.Tensor     # (B,) index of hardest negative prompt on mean views
    detail_margin_views: torch.Tensor # (B, V_total) per-view detail margin


class DetailAwareEoTCritic:
    """Detail-aware, anti-silhouette EoT CLIP critic for targeted exaptation bursts.

    For each view ``v in {0, ..., V_total - 1}`` with L2-normalized CLIP embedding ``z_v``:

        pos_score(z_v) = (1 / P) * sum_{p=1}^P cos(z_v, t_p^+(c))
        neg_score(z_v) = max_{n=1..N} cos(z_v, t_n^-)
        m_detail(z_v)  = pos_score(z_v) - neg_score(z_v)

    Averaging across views with EoT ambiguity variance penalty and optional gentle
    dark/flat floor regularization:

        raw_detail_margin(o) = mean_v[ m_detail(z_v) ]
        u_var(o)             = Var_v[ m_detail(z_v) ]
        u_detail_eot(o)      = raw_detail_margin(o) - gamma_amb * u_var(o) + vis_reg(o)
    """

    def __init__(
        self,
        target_concept: str,
        pos_text_embeds: torch.Tensor,
        neg_text_embeds: torch.Tensor,
        pos_prompts: Sequence[str] | None = None,
        neg_prompts: Sequence[str] = ANTI_SILHOUETTE_NEGATIVE_PROMPTS,
        gamma_amb: float = 50.0,
        brightness_reg_weight: float = 0.15,
        min_brightness: float = 0.08,
        min_contrast: float = 0.05,
    ) -> None:
        if gamma_amb < 0.0:
            raise ValueError(f"gamma_amb must be non-negative, got {gamma_amb}")
        if brightness_reg_weight < 0.0:
            raise ValueError(f"brightness_reg_weight must be non-negative, got {brightness_reg_weight}")
        if pos_text_embeds.ndim != 2 or pos_text_embeds.shape[0] < 1:
            raise ValueError(f"pos_text_embeds must be 2D non-empty, got {tuple(pos_text_embeds.shape)}")
        if neg_text_embeds.ndim != 2 or neg_text_embeds.shape[0] < 1:
            raise ValueError(f"neg_text_embeds must be 2D non-empty, got {tuple(neg_text_embeds.shape)}")
        if pos_text_embeds.shape[1] != neg_text_embeds.shape[1]:
            raise ValueError(
                f"Embedding dim mismatch: pos={pos_text_embeds.shape[1]} vs neg={neg_text_embeds.shape[1]}"
            )

        self.target_concept = str(target_concept)
        self.pos_prompts = (
            tuple(pos_prompts)
            if pos_prompts is not None
            else build_detail_positive_prompts(self.target_concept)
        )
        self.neg_prompts = tuple(neg_prompts)
        self.pos_text_embeds = F.normalize(pos_text_embeds.detach().float().cpu(), p=2, dim=-1, eps=1e-12)
        self.neg_text_embeds = F.normalize(neg_text_embeds.detach().float().cpu(), p=2, dim=-1, eps=1e-12)
        self.gamma_amb = float(gamma_amb)
        self.brightness_reg_weight = float(brightness_reg_weight)
        self.min_brightness = float(min_brightness)
        self.min_contrast = float(min_contrast)

    @classmethod
    def from_clip(
        cls,
        target_concept: str,
        model_name: str = "openai/clip-vit-base-patch16",
        device: str | torch.device = "cpu",
        text_cache: CLIPTextEncoderCache | None = None,
        positive_templates: Sequence[str] = DETAIL_POSITIVE_TEMPLATES,
        negative_prompts: Sequence[str] = ANTI_SILHOUETTE_NEGATIVE_PROMPTS,
        gamma_amb: float = 50.0,
        brightness_reg_weight: float = 0.15,
        min_brightness: float = 0.08,
        min_contrast: float = 0.05,
    ) -> DetailAwareEoTCritic:
        """Construct a ``DetailAwareEoTCritic`` using frozen CLIP text prototypes."""
        pos_prompts = build_detail_positive_prompts(target_concept, templates=positive_templates)
        neg_prompts = tuple(negative_prompts)
        cache = (
            text_cache
            if text_cache is not None
            else get_clip_text_encoder_cache(model_name=model_name, device=device)
        )
        pos_embeds = cache.encode_texts(pos_prompts)
        neg_embeds = cache.encode_texts(neg_prompts)
        return cls(
            target_concept=target_concept,
            pos_text_embeds=pos_embeds,
            neg_text_embeds=neg_embeds,
            pos_prompts=pos_prompts,
            neg_prompts=neg_prompts,
            gamma_amb=gamma_amb,
            brightness_reg_weight=brightness_reg_weight,
            min_brightness=min_brightness,
            min_contrast=min_contrast,
        )

    def compute_visibility_regularization(self, images: torch.Tensor) -> torch.Tensor:
        """Gentle floor penalty against pitch-black outlines or flat blank canvases.

        Returns ``0.0`` identically whenever ``mean_lum >= min_brightness`` and
        ``std_lum >= min_contrast``; smoothly penalizes near-black or flat images.
        """
        x = images.detach().float().clamp(0.0, 1.0)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) images, got {tuple(x.shape)}")
        lum = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]  # (B, H, W)
        mean_lum = lum.mean(dim=(1, 2))
        std_lum = lum.std(dim=(1, 2), unbiased=False)
        dark_pen = F.relu(self.min_brightness - mean_lum)
        flat_pen = F.relu(self.min_contrast - std_lum)
        return -self.brightness_reg_weight * (dark_pen + flat_pen)

    @torch.no_grad()
    def score_clip_views(
        self,
        clip_view_embeds: torch.Tensor,
        images: torch.Tensor | None = None,
    ) -> DetailCriticOutput:
        """Evaluate detail-aware anti-silhouette EoT margin on CLIP view embeddings.

        Args:
            clip_view_embeds: ``(B, V_total, D)`` or ``(B, D)`` CLIP embeddings.
            images: Optional ``(B, 3, H, W)`` RGB images in ``[0, 1]`` for the
                gentle dark/flat visibility floor regularizer.
        """
        if clip_view_embeds.ndim == 2:
            views = clip_view_embeds.unsqueeze(1)
        elif clip_view_embeds.ndim == 3:
            views = clip_view_embeds
        else:
            raise ValueError(
                f"Expected 2D or 3D clip_view_embeds, got shape {tuple(clip_view_embeds.shape)}"
            )

        dev = views.device
        z = F.normalize(views.float(), p=2, dim=-1, eps=1e-12)
        t_pos = self.pos_text_embeds.to(device=dev, dtype=torch.float32)
        t_neg = self.neg_text_embeds.to(device=dev, dtype=torch.float32)

        pos_sims = torch.matmul(z, t_pos.T)  # (B, V, P)
        neg_sims = torch.matmul(z, t_neg.T)  # (B, V, N)

        # Mean over all P detail-aware positive templates minus hardest anti-silhouette negative
        pos_score_views = pos_sims.mean(dim=-1)         # (B, V)
        neg_score_views, _ = neg_sims.max(dim=-1)       # (B, V)
        detail_margin_views = pos_score_views - neg_score_views  # (B, V)

        raw_detail_margin = detail_margin_views.mean(dim=1)  # (B,)
        if detail_margin_views.shape[1] > 1:
            u_var = detail_margin_views.var(dim=1, unbiased=False)
        else:
            u_var = torch.zeros_like(raw_detail_margin)

        if images is not None and self.brightness_reg_weight > 0.0:
            vis_reg = self.compute_visibility_regularization(images).to(device=dev, dtype=torch.float32)
        else:
            vis_reg = torch.zeros_like(raw_detail_margin)

        u_detail_eot = raw_detail_margin - self.gamma_amb * u_var + vis_reg
        pos_sim_mean = pos_score_views.mean(dim=1)
        neg_sim_max = neg_score_views.mean(dim=1)
        hardest_neg_idx = neg_sims.mean(dim=1).argmax(dim=-1)

        return DetailCriticOutput(
            u_detail_eot=u_detail_eot,
            raw_detail_margin=raw_detail_margin,
            u_var=u_var,
            visibility_reg=vis_reg,
            pos_sim_mean=pos_sim_mean,
            neg_sim_max=neg_sim_max,
            hardest_neg_idx=hardest_neg_idx,
            detail_margin_views=detail_margin_views,
        )


class MultiConceptDetailScorer:
    """Zero-vision-overhead vectorized ``u_detail_eot`` bank across all concepts.

    Precomputes the un-renormalized mean of the L2-normalized positive detail
    prompt embeddings ``t_bar_k^+ = (1/P) sum_p t_{k,p}^+`` for every concept ``k``
    together with the shared ``ANTI_SILHOUETTE_NEGATIVE_PROMPTS`` embeddings once
    from ``CLIPTextEncoderCache``. Because cosine similarity is linear in the
    right argument, ``<z_v, t_bar_k^+>`` equals ``(1/P) sum_p cos(z_v, t_{k,p}^+)``
    to float32 machine precision (``~3e-8``), allowing ``MultiNicheBranchingArchive``
    to rank and retain elites by ``u_detail_eot`` symmetrically for BOTH flat
    branching and cascading exaptation with **zero extra image-encoder passes**
    (``<0.1 ms`` per generation).
    """

    def __init__(
        self,
        concept_labels: Sequence[str],
        pos_mean_embeds: torch.Tensor,
        neg_text_embeds: torch.Tensor,
        gamma_amb: float = 50.0,
        brightness_reg_weight: float = 0.15,
        min_brightness: float = 0.08,
        min_contrast: float = 0.05,
        text_cache: CLIPTextEncoderCache | None = None,
        positive_templates: Sequence[str] = DETAIL_POSITIVE_TEMPLATES,
    ) -> None:
        if gamma_amb < 0.0:
            raise ValueError(f"gamma_amb must be non-negative, got {gamma_amb}")
        if brightness_reg_weight < 0.0:
            raise ValueError(
                f"brightness_reg_weight must be non-negative, got {brightness_reg_weight}"
            )
        if pos_mean_embeds.ndim != 2 or pos_mean_embeds.shape[0] != len(concept_labels):
            raise ValueError(
                f"pos_mean_embeds shape {tuple(pos_mean_embeds.shape)} must match "
                f"len(concept_labels)={len(concept_labels)}"
            )
        if neg_text_embeds.ndim not in (2, 3) or neg_text_embeds.shape[-2] < 1:
            raise ValueError(
                f"neg_text_embeds must be 2D (N, D) or 3D (K, N, D), got {tuple(neg_text_embeds.shape)}"
            )
        if neg_text_embeds.ndim == 3 and neg_text_embeds.shape[0] != len(concept_labels):
            raise ValueError(
                f"3D neg_text_embeds leading dim {neg_text_embeds.shape[0]} must match "
                f"len(concept_labels)={len(concept_labels)}"
            )
        if pos_mean_embeds.shape[1] != neg_text_embeds.shape[-1]:
            raise ValueError(
                f"Embedding dim mismatch: pos={pos_mean_embeds.shape[1]} "
                f"vs neg={neg_text_embeds.shape[-1]}"
            )

        self.concept_labels: list[str] = [str(c) for c in concept_labels]
        self._label_to_idx: dict[str, int] = {c: i for i, c in enumerate(self.concept_labels)}
        # Keep pos_mean_embeds un-renormalized so dot(z, pos_mean) == mean_p dot(z, t_p^+) exactly.
        self.pos_mean_embeds = pos_mean_embeds.detach().float().cpu().clone()
        self.neg_text_embeds = F.normalize(
            neg_text_embeds.detach().float().cpu(), p=2, dim=-1, eps=1e-12
        )
        self.gamma_amb = float(gamma_amb)
        self.brightness_reg_weight = float(brightness_reg_weight)
        self.min_brightness = float(min_brightness)
        self.min_contrast = float(min_contrast)
        self._text_cache = text_cache
        self._positive_templates = tuple(positive_templates)

    @classmethod
    def from_clip_cache(
        cls,
        concept_labels: Sequence[str],
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cpu",
        text_cache: CLIPTextEncoderCache | None = None,
        positive_templates: Sequence[str] = DETAIL_POSITIVE_TEMPLATES,
        negative_prompts: Sequence[str] = ANTI_SILHOUETTE_NEGATIVE_PROMPTS,
        gamma_amb: float = 50.0,
        brightness_reg_weight: float = 0.15,
        min_brightness: float = 0.08,
        min_contrast: float = 0.05,
    ) -> MultiConceptDetailScorer:
        """Precompute the vectorized detail-aware text bank once via ``CLIPTextEncoderCache``."""
        cache = (
            text_cache
            if text_cache is not None
            else get_clip_text_encoder_cache(model_name=model_name, device=device)
        )
        labels = [str(c) for c in concept_labels]
        templates = tuple(positive_templates)
        all_pos_prompts: list[str] = []
        for label in labels:
            all_pos_prompts.extend(build_detail_positive_prompts(label, templates=templates))
        pos_all = cache.encode_texts(all_pos_prompts)  # (K * P, D), L2-normalized per prompt
        pos_mean = pos_all.reshape(len(labels), len(templates), -1).mean(dim=1)  # (K, D)
        neg_embeds = cache.encode_texts(tuple(negative_prompts))  # (N, D)
        return cls(
            concept_labels=labels,
            pos_mean_embeds=pos_mean,
            neg_text_embeds=neg_embeds,
            gamma_amb=gamma_amb,
            brightness_reg_weight=brightness_reg_weight,
            min_brightness=min_brightness,
            min_contrast=min_contrast,
            text_cache=cache,
            positive_templates=templates,
        )

    @classmethod
    def from_critic_factory(
        cls,
        concept_labels: Sequence[str],
        critic_factory: Any,
    ) -> MultiConceptDetailScorer:
        """Build a vectorized detail bank from a ``critic_factory(concept) -> DetailAwareEoTCritic``."""
        labels = [str(c) for c in concept_labels]
        if not labels:
            raise ValueError("concept_labels must be non-empty.")
        critics = [critic_factory(c) for c in labels]
        pos_mean = torch.stack([cr.pos_text_embeds.float().mean(dim=0) for cr in critics], dim=0)
        first = critics[0]
        # Share 2D negatives if all critics use identical negative banks, else keep 3D (K, N, D).
        same_neg = all(
            cr.neg_text_embeds.shape == first.neg_text_embeds.shape
            and torch.allclose(cr.neg_text_embeds.float(), first.neg_text_embeds.float(), atol=1e-6)
            for cr in critics[1:]
        )
        if same_neg:
            neg_embeds = first.neg_text_embeds.float()
        else:
            neg_embeds = torch.stack([cr.neg_text_embeds.float() for cr in critics], dim=0)
        return cls(
            concept_labels=labels,
            pos_mean_embeds=pos_mean,
            neg_text_embeds=neg_embeds,
            gamma_amb=first.gamma_amb,
            brightness_reg_weight=first.brightness_reg_weight,
            min_brightness=first.min_brightness,
            min_contrast=first.min_contrast,
            text_cache=None,
        )

    def _ensure_concept_index(self, label: str) -> int:
        key = str(label)
        idx = self._label_to_idx.get(key)
        if idx is not None:
            return idx
        if self._text_cache is None:
            raise KeyError(
                f"Concept {key!r} not in MultiConceptDetailScorer bank and no text_cache attached."
            )
        pos_prompts = build_detail_positive_prompts(key, templates=self._positive_templates)
        pos_mean_vec = self._text_cache.encode_texts(pos_prompts).mean(dim=0, keepdim=True)
        idx = len(self.concept_labels)
        self.concept_labels.append(key)
        self._label_to_idx[key] = idx
        self.pos_mean_embeds = torch.cat((self.pos_mean_embeds, pos_mean_vec.float().cpu()), dim=0)
        return idx

    def compute_visibility_regularization(self, images: torch.Tensor) -> torch.Tensor:
        """Identical visibility floor regularizer to ``DetailAwareEoTCritic``."""
        x = images.detach().float().clamp(0.0, 1.0)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) images, got {tuple(x.shape)}")
        lum = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        mean_lum = lum.mean(dim=(1, 2))
        std_lum = lum.std(dim=(1, 2), unbiased=False)
        dark_pen = F.relu(self.min_brightness - mean_lum)
        flat_pen = F.relu(self.min_contrast - std_lum)
        return -self.brightness_reg_weight * (dark_pen + flat_pen)

    @torch.no_grad()
    def score_selected_concepts(
        self,
        clip_view_embeds: torch.Tensor,
        concept_labels: Sequence[str],
        images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact ``u_detail_eot`` for each candidate's assigned concept label.

        Args:
            clip_view_embeds: ``(B, V_total, D)`` or ``(B, D)`` CLIP embeddings.
            concept_labels: Length-``B`` sequence of target concept labels.
            images: Optional ``(B, 3, H, W)`` RGB images in ``[0, 1]`` for the
                gentle dark/flat visibility floor regularizer.

        Returns:
            ``(B,)`` float32 CPU tensor of exact ``u_detail_eot`` scores.
        """
        if clip_view_embeds.ndim == 2:
            views = clip_view_embeds.unsqueeze(1)
        elif clip_view_embeds.ndim == 3:
            views = clip_view_embeds
        else:
            raise ValueError(
                f"Expected 2D or 3D clip_view_embeds, got shape {tuple(clip_view_embeds.shape)}"
            )
        batch_size = int(views.shape[0])
        if len(concept_labels) != batch_size:
            raise ValueError(
                f"len(concept_labels)={len(concept_labels)} != batch_size={batch_size}"
            )
        if batch_size == 0:
            return torch.empty(0, dtype=torch.float32)

        idxs = torch.tensor(
            [self._ensure_concept_index(c) for c in concept_labels], dtype=torch.long
        )
        z = F.normalize(views.detach().float().cpu(), p=2, dim=-1, eps=1e-12)  # (B, V, D)
        t_pos = self.pos_mean_embeds[idxs]  # (B, D)
        t_neg = self.neg_text_embeds  # (N, D)

        pos_score_views = (z * t_pos.unsqueeze(1)).sum(dim=-1)  # (B, V)
        if t_neg.ndim == 2:
            neg_score_views = torch.matmul(z, t_neg.T).max(dim=-1).values  # (B, V)
        else:
            t_neg_sel = t_neg[idxs]  # (B, N, D)
            neg_score_views = torch.einsum("bvd,bnd->bvn", z, t_neg_sel).max(dim=-1).values  # (B, V)
        detail_margin_views = pos_score_views - neg_score_views  # (B, V)

        raw_detail_margin = detail_margin_views.mean(dim=1)  # (B,)
        if detail_margin_views.shape[1] > 1:
            u_var = detail_margin_views.var(dim=1, unbiased=False)
        else:
            u_var = torch.zeros_like(raw_detail_margin)

        if images is not None and self.brightness_reg_weight > 0.0:
            vis_reg = self.compute_visibility_regularization(images).cpu()
        else:
            vis_reg = torch.zeros_like(raw_detail_margin)

        return raw_detail_margin - self.gamma_amb * u_var + vis_reg

    @torch.no_grad()
    def score_concept(
        self,
        clip_view_embeds: torch.Tensor,
        concept_label: str,
        images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact ``u_detail_eot`` for a batch against a single ``concept_label``."""
        batch_size = int(clip_view_embeds.shape[0])
        return self.score_selected_concepts(
            clip_view_embeds=clip_view_embeds,
            concept_labels=[str(concept_label)] * batch_size,
            images=images,
        )


# ---------------------------------------------------------------------------
# Exaptation Burst Configuration, Records & Runner
# ---------------------------------------------------------------------------


@dataclass
class ExaptationBurstConfig:
    """Hyperparameters for an isolated Phase 11 Exaptation Refinement Burst."""

    target_concept: str
    source_concept: str = ""
    pop_size: int = 32
    num_parents: int = 8
    elitism: int = 2
    generations: int = 120
    render_size: int = 112
    color_mode: str = "hsv"
    activation_preset: str = "default"
    radial_scale: float = 1.0
    activations: list[str] = field(
        default_factory=lambda: [
            "gaussian",
            "sin",
            "cos",
            "tanh",
            "sigmoid",
            "abs",
            "identity",
        ]
    )
    jitter_views: int = 1
    jitter_max_shift_px: float = 1.0

    # Two-Timescale Active Inference weights
    lambda_prag: float = 3.0
    lambda_epi: float = 0.4
    gamma_amb: float = 50.0
    brightness_reg_weight: float = 0.15
    min_brightness: float = 0.08
    min_contrast: float = 0.05
    boltzmann_beta: float = 2.5

    # Clade-local DINOv2 RFF-BLR observer
    rff_dim: int = 1024
    rff_lengthscales: tuple[float, ...] = (0.4, 0.8, 1.4)
    prior_precision: float = 1.0
    sigma0_sq: float = 0.05
    alpha_jit: float = 2.0
    preseed_trivial: bool = True

    # Snapshots, models, and determinism
    snapshot_gens: tuple[int, ...] = (0, 40, 80, 119)
    dinov2_model_name: str = "facebook/dinov2-small"
    dinov2_pooling: str = "cls"
    clip_model_name: str = "openai/clip-vit-base-patch16"
    use_amp_bf16: bool = True
    cpu_bf16: bool = True
    device: str = "cpu"
    seed: int = 42

    # Gentle refinement mutation parameters (preserves compact UFR structure)
    init_weight_mutate_rate: float = 0.65
    init_weight_mutate_power: float = 0.18
    init_weight_replace_rate: float = 0.03
    init_bias_mutate_rate: float = 0.40
    init_bias_mutate_power: float = 0.15
    init_activation_mutate_rate: float = 0.05
    init_add_conn_rate: float = 0.08
    init_add_node_rate: float = 0.04
    init_toggle_conn_rate: float = 0.02

    weight_mutate_rate: float = 0.75
    weight_mutate_power: float = 0.22
    weight_replace_rate: float = 0.05
    bias_mutate_rate: float = 0.45
    bias_mutate_power: float = 0.18
    bias_replace_rate: float = 0.03
    activation_mutate_rate: float = 0.08
    add_conn_rate: float = 0.10
    add_node_rate: float = 0.05
    toggle_conn_rate: float = 0.03
    crossover_rate: float = 0.50
    max_nodes: int = 64
    max_conns: int = 256
    # Crossover of two parents with equal scores, as ``NEATConfig.tie_inherits_both``.
    tie_inherits_both: bool = True

    def __post_init__(self) -> None:
        if self.pop_size < 1:
            raise ValueError(f"pop_size must be >= 1, got {self.pop_size}")
        if self.num_parents < 1:
            raise ValueError(f"num_parents must be >= 1, got {self.num_parents}")
        if self.elitism < 0:
            raise ValueError(f"elitism must be >= 0, got {self.elitism}")
        if self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")

    def to_cppn_config(self) -> CPPNConfig:
        return CPPNConfig(
            render_size=self.render_size,
            color_mode=self.color_mode,
            activations=list(self.activations),
            activation_preset=self.activation_preset,
            radial_scale=self.radial_scale,
        )

    def to_init_neat_config(self) -> NEATConfig:
        return NEATConfig(
            weight_mutate_rate=self.init_weight_mutate_rate,
            weight_mutate_power=self.init_weight_mutate_power,
            weight_replace_rate=self.init_weight_replace_rate,
            bias_mutate_rate=self.init_bias_mutate_rate,
            bias_mutate_power=self.init_bias_mutate_power,
            bias_replace_rate=0.02,
            activation_mutate_rate=self.init_activation_mutate_rate,
            add_conn_rate=self.init_add_conn_rate,
            add_node_rate=self.init_add_node_rate,
            toggle_conn_rate=self.init_toggle_conn_rate,
            crossover_rate=0.0,
            max_nodes=self.max_nodes,
            max_conns=self.max_conns,
            elitism=self.elitism,
        )

    def to_burst_neat_config(self) -> NEATConfig:
        return NEATConfig(
            weight_mutate_rate=self.weight_mutate_rate,
            weight_mutate_power=self.weight_mutate_power,
            weight_replace_rate=self.weight_replace_rate,
            bias_mutate_rate=self.bias_mutate_rate,
            bias_mutate_power=self.bias_mutate_power,
            bias_replace_rate=self.bias_replace_rate,
            activation_mutate_rate=self.activation_mutate_rate,
            add_conn_rate=self.add_conn_rate,
            add_node_rate=self.add_node_rate,
            toggle_conn_rate=self.toggle_conn_rate,
            crossover_rate=self.crossover_rate,
            max_nodes=self.max_nodes,
            max_conns=self.max_conns,
            elitism=self.elitism,
            target_species=4,
            tie_inherits_both=self.tie_inherits_both,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_concept": self.target_concept,
            "source_concept": self.source_concept,
            "pop_size": self.pop_size,
            "num_parents": self.num_parents,
            "elitism": self.elitism,
            "generations": self.generations,
            "render_size": self.render_size,
            "color_mode": self.color_mode,
            "activation_preset": self.activation_preset,
            "radial_scale": self.radial_scale,
            "activations": list(self.activations),
            "jitter_views": self.jitter_views,
            "jitter_max_shift_px": self.jitter_max_shift_px,
            "lambda_prag": self.lambda_prag,
            "lambda_epi": self.lambda_epi,
            "gamma_amb": self.gamma_amb,
            "brightness_reg_weight": self.brightness_reg_weight,
            "min_brightness": self.min_brightness,
            "min_contrast": self.min_contrast,
            "boltzmann_beta": self.boltzmann_beta,
            "snapshot_gens": list(self.snapshot_gens),
            "dinov2_model_name": self.dinov2_model_name,
            "dinov2_pooling": self.dinov2_pooling,
            "clip_model_name": self.clip_model_name,
            "use_amp_bf16": self.use_amp_bf16,
            "cpu_bf16": self.cpu_bf16,
            "seed": self.seed,
            # Newer than the stored bursts; left out at the value that describes them.
            **({} if self.tie_inherits_both else {"tie_inherits_both": False}),
        }


@dataclass
class BurstSnapshot:
    """Progression snapshot captured at a burst milestone generation."""

    generation: int
    genome: Genome
    u_detail_eot: float
    raw_detail_margin: float
    u_var: float
    visibility_reg: float
    pos_sim_mean: float
    neg_sim_max: float
    hardest_neg_prompt: str
    clade_bald: float
    num_nodes: int
    num_conns: int
    max_depth: int

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "generation": int(self.generation),
            "genome_id": int(self.genome.genome_id),
            "u_detail_eot": float(self.u_detail_eot),
            "raw_detail_margin": float(self.raw_detail_margin),
            "u_var": float(self.u_var),
            "visibility_reg": float(self.visibility_reg),
            "pos_sim_mean": float(self.pos_sim_mean),
            "neg_sim_max": float(self.neg_sim_max),
            "hardest_neg_prompt": str(self.hardest_neg_prompt),
            "clade_bald": float(self.clade_bald),
            "num_nodes": int(self.num_nodes),
            "num_conns": int(self.num_conns),
            "max_depth": int(self.max_depth),
        }


@dataclass
class BurstGenerationRecord:
    """Per-generation telemetry from ``ExaptationBurstRunner``."""

    generation: int
    best_u_detail_eot: float
    mean_u_detail_eot: float
    best_raw_detail_margin: float
    mean_raw_detail_margin: float
    best_u_var: float
    mean_clade_bald: float
    mean_nodes: float
    mean_conns: float
    best_nodes: int
    best_conns: int
    best_depth: int
    active_species: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": int(self.generation),
            "best_u_detail_eot": float(self.best_u_detail_eot),
            "mean_u_detail_eot": float(self.mean_u_detail_eot),
            "best_raw_detail_margin": float(self.best_raw_detail_margin),
            "mean_raw_detail_margin": float(self.mean_raw_detail_margin),
            "best_u_var": float(self.best_u_var),
            "mean_clade_bald": float(self.mean_clade_bald),
            "mean_nodes": float(self.mean_nodes),
            "mean_conns": float(self.mean_conns),
            "best_nodes": int(self.best_nodes),
            "best_conns": int(self.best_conns),
            "best_depth": int(self.best_depth),
            "active_species": int(self.active_species),
        }


@dataclass
class ExaptationBurstResult:
    """Full result bundle of a completed Exaptation Burst (or From-Scratch Control)."""

    run_name: str
    target_concept: str
    source_concept: str
    is_from_scratch: bool
    config: ExaptationBurstConfig
    before_snapshot: BurstSnapshot
    final_snapshot: BurstSnapshot
    snapshots: dict[int, BurstSnapshot]
    history: list[BurstGenerationRecord]
    wall_time_s: float

    @property
    def u_detail_eot_gain(self) -> float:
        return float(self.final_snapshot.u_detail_eot - self.before_snapshot.u_detail_eot)

    @property
    def raw_detail_margin_gain(self) -> float:
        return float(self.final_snapshot.raw_detail_margin - self.before_snapshot.raw_detail_margin)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "target_concept": self.target_concept,
            "source_concept": self.source_concept,
            "is_from_scratch": self.is_from_scratch,
            "wall_time_s": float(self.wall_time_s),
            "u_detail_eot_gain": self.u_detail_eot_gain,
            "raw_detail_margin_gain": self.raw_detail_margin_gain,
            "before": self.before_snapshot.to_meta_dict(),
            "final": self.final_snapshot.to_meta_dict(),
            "snapshots": {
                str(g): snap.to_meta_dict() for g, snap in sorted(self.snapshots.items())
            },
            "config": self.config.to_dict(),
        }


def sync_tracker_to_genome(genome: Genome) -> InnovationTracker:
    """Create a fresh ``InnovationTracker`` positioned strictly past all IDs in ``genome``."""
    max_node_id = max(genome.nodes.keys(), default=6)
    max_innov_id = max(genome.connections.keys(), default=-1)
    tracker = InnovationTracker(initial_node_id=max_node_id + 1)
    tracker.load_state_dict(
        {
            "next_innovation": max_innov_id + 1,
            "next_node_id": max_node_id + 1,
            "next_genome_id": max(0, int(genome.genome_id)) + 1,
        }
    )
    return tracker


def load_niche_stepping_stone(
    checkpoint_path: str | Path,
    concept_label: str,
    rank: int = 0,
) -> tuple[Genome, dict[str, Any]]:
    """Load an archived stepping-stone ``Genome`` and metadata from a Phase 10 checkpoint."""
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.engine.branching_archive import NicheEntry

    ckpt = safe_load_checkpoint(Path(checkpoint_path))
    archive_state = ckpt.get("archive", {})
    niches = archive_state.get("niches", {})
    if concept_label not in niches or not niches[concept_label]:
        available = sorted(niches.keys())
        raise KeyError(
            f"Concept '{concept_label}' not found in archive at {checkpoint_path}. "
            f"Available ({len(available)}): {available[:15]}..."
        )
    bucket = niches[concept_label]
    if rank < 0 or rank >= len(bucket):
        raise IndexError(f"Rank {rank} out of range for concept '{concept_label}' (count={len(bucket)})")
    entry = NicheEntry.from_dict(bucket[rank])
    meta = entry.to_meta_dict()
    return entry.genome.clone(), meta


class ExaptationBurstRunner:
    """Runs an isolated Two-Timescale Active Inference Exaptation Refinement Burst.

    Can be constructed with a shared ``MultiBackboneEncoder`` (or any compatible
    dual-embedding ``BaseEncoder`` exposing ``dino_dim`` and ``clip_dim``) and a
    ``DetailAwareEoTCritic`` so multiple sequential bursts reuse frozen backbones
    without reloading weights.
    """

    def __init__(
        self,
        config: ExaptationBurstConfig,
        encoder: BaseEncoder | None = None,
        critic: DetailAwareEoTCritic | None = None,
        text_cache: CLIPTextEncoderCache | None = None,
    ) -> None:
        self.cfg = config
        self.device = resolve_device(config.device)
        self.cppn_cfg = config.to_cppn_config()
        self.init_neat_cfg = config.to_init_neat_config()
        self.burst_neat_cfg = config.to_burst_neat_config()
        self.sel_cfg = SelectionConfig(
            mode="boltzmann",
            num_parents=config.num_parents,
            beta=config.boltzmann_beta,
            adaptive_beta=False,
        )

        self.renderer = CPPNRenderer(self.cppn_cfg, device=self.device)

        if encoder is not None:
            self.encoder = encoder
            # VE-04: Validate dual-backbone dimensions and CLIP backbone identity
            if not (hasattr(self.encoder, "dino_dim") and hasattr(self.encoder, "clip_dim")):
                raise ValueError(
                    "Provided encoder must expose both 'dino_dim' and 'clip_dim' attributes "
                    "(e.g., MultiBackboneEncoder)."
                )
            enc_clip_name = getattr(self.encoder, "clip_model_name", None)
            if enc_clip_name is not None and str(enc_clip_name) != str(config.clip_model_name):
                raise ValueError(
                    f"CLIP backbone mismatch between shared encoder ({enc_clip_name!r}) and "
                    f"ExaptationBurstConfig.clip_model_name ({config.clip_model_name!r}). "
                    "Both must use the exact same CLIP model so image and text embeddings live "
                    "in a compatible representation space."
                )
        else:
            self.encoder = MultiBackboneEncoder(
                dinov2_model_name=config.dinov2_model_name,
                clip_model_name=config.clip_model_name,
                device=self.device,
                dinov2_pooling=config.dinov2_pooling,
                use_amp_bf16=config.use_amp_bf16,
                cpu_bf16=config.cpu_bf16,
            )

        self.dino_dim = int(getattr(self.encoder, "dino_dim"))
        self.clip_dim = int(getattr(self.encoder, "clip_dim"))
        if self.dino_dim <= 0 or self.clip_dim <= 0:
            raise ValueError(
                f"Encoder dino_dim ({self.dino_dim}) and clip_dim ({self.clip_dim}) must be positive."
            )

        if critic is not None:
            self.critic = critic
        else:
            self.critic = DetailAwareEoTCritic.from_clip(
                target_concept=config.target_concept,
                model_name=config.clip_model_name,
                device=self.device,
                text_cache=text_cache,
                gamma_amb=config.gamma_amb,
                brightness_reg_weight=config.brightness_reg_weight,
                min_brightness=config.min_brightness,
                min_contrast=config.min_contrast,
            )
        critic_dim = int(self.critic.pos_text_embeds.shape[-1])
        if critic_dim != self.clip_dim:
            raise ValueError(
                f"Critic CLIP text embedding dim ({critic_dim}) does not match "
                f"encoder clip_dim ({self.clip_dim})."
            )

    def _make_snapshot(
        self,
        generation: int,
        genome: Genome,
        idx: int,
        critic_out: DetailCriticOutput,
        bald_scores: torch.Tensor,
    ) -> BurstSnapshot:
        neg_idx = int(critic_out.hardest_neg_idx[idx].item())
        neg_prompt = (
            self.critic.neg_prompts[neg_idx]
            if 0 <= neg_idx < len(self.critic.neg_prompts)
            else f"neg_{neg_idx}"
        )
        return BurstSnapshot(
            generation=int(generation),
            genome=genome.clone(),
            u_detail_eot=float(critic_out.u_detail_eot[idx].item()),
            raw_detail_margin=float(critic_out.raw_detail_margin[idx].item()),
            u_var=float(critic_out.u_var[idx].item()),
            visibility_reg=float(critic_out.visibility_reg[idx].item()),
            pos_sim_mean=float(critic_out.pos_sim_mean[idx].item()),
            neg_sim_max=float(critic_out.neg_sim_max[idx].item()),
            hardest_neg_prompt=neg_prompt,
            clade_bald=float(bald_scores[idx].item()),
            num_nodes=len(genome.nodes),
            num_conns=len(genome.enabled_connections()),
            max_depth=int(genome.max_depth),
        )

    def _build_initial_population(
        self,
        stepping_stone: Genome | None,
        rng: random.Random,
    ) -> tuple[list[Genome], InnovationTracker]:
        if stepping_stone is not None:
            tracker = sync_tracker_to_genome(stepping_stone)
            seed_genome = stepping_stone.clone()
            population: list[Genome] = [seed_genome]
            tracker.reset_generation()
            for _ in range(self.cfg.pop_size - 1):
                child = seed_genome.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parent_ids=(seed_genome.genome_id,),
                )
                mutate_genome(child, self.init_neat_cfg, self.cppn_cfg, tracker, rng)
                population.append(child)
            return population, tracker

        # Gen-0 From-Scratch Control: random minimal CPPNs
        tracker = InnovationTracker(initial_node_id=self.cppn_cfg.num_inputs + self.cppn_cfg.num_outputs)
        population = [
            create_initial_genome(self.cppn_cfg, tracker, rng)
            for _ in range(self.cfg.pop_size)
        ]
        return population, tracker

    def _reproduce_with_raw_elitism(
        self,
        population: list[Genome],
        combined_scores: list[float],
        raw_u_detail: list[float],
        raw_margin: list[float],
        parent_indices: list[int],
        tracker: InnovationTracker,
        rng: random.Random,
    ) -> list[Genome]:
        """Carry top-``elitism`` elites by raw ``u_detail_eot`` unchanged and breed the rest."""
        tracker.reset_generation()
        next_pop: list[Genome] = []

        # 1. Strict raw u_detail_eot elitism (guarantees monotonic preservation of visual gains)
        ranked_by_raw = sorted(
            range(len(population)),
            key=lambda i: (raw_u_detail[i], raw_margin[i]),
            reverse=True,
        )
        num_elites = min(max(0, int(self.cfg.elitism)), len(population), self.cfg.pop_size)
        elite_indices = ranked_by_raw[:num_elites]
        for idx in elite_indices:
            parent = population[idx]
            elite = parent.clone(
                new_genome_id=tracker.next_genome_id(),
                parent_ids=(parent.genome_id,),
            )
            next_pop.append(elite)

        # Breeding pool: Boltzmann-selected parents + top raw elite if not already present
        breeding_pool = list(parent_indices)
        if elite_indices and elite_indices[0] not in breeding_pool:
            breeding_pool.append(elite_indices[0])

        by_species: dict[int, list[int]] = {}
        for idx in breeding_pool:
            by_species.setdefault(population[idx].species_id, []).append(idx)

        # 2. Fill remaining slots via crossover + NEAT refinement mutation
        while len(next_pop) < self.cfg.pop_size:
            i1 = rng.choice(breeding_pool)
            p1 = population[i1]
            if len(breeding_pool) > 1 and rng.random() < self.burst_neat_cfg.crossover_rate:
                same_sp = [j for j in by_species.get(p1.species_id, ()) if j != i1]
                if same_sp:
                    i2 = rng.choice(same_sp)
                else:
                    others = [j for j in breeding_pool if j != i1]
                    i2 = rng.choice(others)
                child = crossover(
                    p1,
                    population[i2],
                    combined_scores[i1],
                    combined_scores[i2],
                    tracker,
                    rng,
                    max_nodes=self.burst_neat_cfg.max_nodes,
                    max_conns=self.burst_neat_cfg.max_conns,
                    tie_inherits_both=self.burst_neat_cfg.tie_inherits_both,
                )
            else:
                child = p1.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parent_ids=(p1.genome_id,),
                )
            mutate_genome(child, self.burst_neat_cfg, self.cppn_cfg, tracker, rng)
            next_pop.append(child)

        return next_pop

    @torch.no_grad()
    def run(
        self,
        stepping_stone: Genome | None = None,
        run_name: str | None = None,
        progress_callback: Any | None = None,
        preseed_dino_batch: EncodedBatch | None = None,
    ) -> ExaptationBurstResult:
        """Execute the 120-gen isolated Exaptation Burst (or From-Scratch Control)."""
        t0 = time.perf_counter()
        rng = random.Random(self.cfg.seed)
        torch_gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)

        is_from_scratch = stepping_stone is None
        source_concept = (
            "from_scratch"
            if is_from_scratch
            else (self.cfg.source_concept or self.cfg.target_concept)
        )
        effective_run_name = (
            run_name
            if run_name is not None
            else (
                f"from_scratch_{self.cfg.target_concept.replace(' ', '_')}"
                if is_from_scratch
                else self.cfg.target_concept.replace(" ", "_")
            )
        )

        # Fresh clade-local RFF-BLR observer in DINOv2 space
        clade_observer = RffBlrObserver(
            embed_dim=self.dino_dim,
            num_features=self.cfg.rff_dim,
            lengthscales=self.cfg.rff_lengthscales,
            prior_precision=self.cfg.prior_precision,
            sigma0_sq=self.cfg.sigma0_sq,
            alpha_jit=self.cfg.alpha_jit,
            seed=self.cfg.seed,
            device=self.device,
        )
        if self.cfg.preseed_trivial:
            if preseed_dino_batch is not None:
                clade_observer.preseed(preseed_dino_batch)
            else:
                trivial_imgs = make_trivial_stimuli(
                    render_size=self.cfg.render_size,
                    device=self.device,
                    seed=self.cfg.seed,
                )
                dino_sub = getattr(self.encoder, "dinov2", None)
                if isinstance(dino_sub, BaseEncoder):
                    trivial_dino = dino_sub.encode_with_jitter(
                        trivial_imgs,
                        num_views=self.cfg.jitter_views,
                        max_shift_px=self.cfg.jitter_max_shift_px,
                    )
                else:
                    trivial_enc = self.encoder.encode_with_jitter(
                        trivial_imgs,
                        num_views=self.cfg.jitter_views,
                        max_shift_px=self.cfg.jitter_max_shift_px,
                    )
                    trivial_dino = _extract_dino_subbatch(trivial_enc, self.dino_dim)
                clade_observer.preseed(trivial_dino)

        population, tracker = self._build_initial_population(stepping_stone, rng)
        speciator = Speciator(self.burst_neat_cfg)

        if int(self.cfg.generations) < 1:
            raise ValueError(f"ExaptationBurstConfig.generations must be >= 1, got {self.cfg.generations}")
        last_gen = int(self.cfg.generations) - 1
        snapshot_set = set(int(g) for g in self.cfg.snapshot_gens if 0 <= int(g) <= last_gen)
        snapshot_set.add(0)
        snapshot_set.add(last_gen)

        snapshots: dict[int, BurstSnapshot] = {}
        history: list[BurstGenerationRecord] = []
        before_snapshot: BurstSnapshot | None = None
        final_snapshot: BurstSnapshot | None = None

        for gen in range(self.cfg.generations):
            species = speciator.speciate(population, rng)

            images = self.renderer.render_batch(population, render_size=self.cfg.render_size)
            enc_batch = self.encoder.encode_with_jitter(
                images,
                num_views=self.cfg.jitter_views,
                max_shift_px=self.cfg.jitter_max_shift_px,
            )
            dino_batch = _extract_dino_subbatch(enc_batch, self.dino_dim)
            clip_views = _extract_clip_view_embeddings(enc_batch, self.dino_dim, self.clip_dim)

            bald_out = clade_observer.score(dino_batch)
            bald_scores = bald_out.score.detach().float().cpu()

            critic_out = self.critic.score_clip_views(clip_views, images=images)
            u_detail = critic_out.u_detail_eot.detach().float().cpu()
            raw_margin = critic_out.raw_detail_margin.detach().float().cpu()
            u_var = critic_out.u_var.detach().float().cpu()

            z_prag = zscore_1d(u_detail)
            z_epi = zscore_1d(bald_scores)
            combined_scores = self.cfg.lambda_prag * z_prag + self.cfg.lambda_epi * z_epi

            # Best candidate in this generation by raw u_detail_eot
            raw_u_list = u_detail.tolist()
            raw_m_list = raw_margin.tolist()
            best_idx = max(range(len(population)), key=lambda i: (raw_u_list[i], raw_m_list[i]))
            best_g = population[best_idx]

            # Record exact unmutated stepping stone as Gen-0 Before snapshot (or Gen-0 best for from-scratch)
            if gen == 0:
                ref_idx = 0 if not is_from_scratch else best_idx
                before_snapshot = self._make_snapshot(
                    generation=0,
                    genome=population[ref_idx],
                    idx=ref_idx,
                    critic_out=critic_out,
                    bald_scores=bald_scores,
                )
                snapshots[0] = before_snapshot
            elif gen in snapshot_set:
                snapshots[gen] = self._make_snapshot(
                    generation=gen,
                    genome=best_g,
                    idx=best_idx,
                    critic_out=critic_out,
                    bald_scores=bald_scores,
                )

            if gen == last_gen:
                final_snapshot = self._make_snapshot(
                    generation=gen,
                    genome=best_g,
                    idx=best_idx,
                    critic_out=critic_out,
                    bald_scores=bald_scores,
                )
                if last_gen > 0 or 0 not in snapshots:
                    snapshots[last_gen] = final_snapshot

            mean_nodes = sum(len(g.nodes) for g in population) / len(population)
            mean_conns = sum(len(g.enabled_connections()) for g in population) / len(population)
            rec = BurstGenerationRecord(
                generation=gen,
                best_u_detail_eot=float(u_detail[best_idx].item()),
                mean_u_detail_eot=float(u_detail.mean().item()),
                best_raw_detail_margin=float(raw_margin[best_idx].item()),
                mean_raw_detail_margin=float(raw_margin.mean().item()),
                best_u_var=float(u_var[best_idx].item()),
                mean_clade_bald=float(bald_scores.mean().item()),
                mean_nodes=float(mean_nodes),
                mean_conns=float(mean_conns),
                best_nodes=len(best_g.nodes),
                best_conns=len(best_g.enabled_connections()),
                best_depth=int(best_g.max_depth),
                active_species=len(species),
            )
            history.append(rec)

            if progress_callback is not None:
                progress_callback(gen, rec)

            # Boltzmann parent selection on combined Two-Timescale EFE score
            sel = boltzmann_select(combined_scores, self.sel_cfg, generator=torch_gen)
            clade_observer.update(
                dino_batch,
                selected_indices=sel.parent_indices,
                generation=gen,
            )

            if gen < last_gen:
                population = self._reproduce_with_raw_elitism(
                    population=population,
                    combined_scores=combined_scores.tolist(),
                    raw_u_detail=raw_u_list,
                    raw_margin=raw_m_list,
                    parent_indices=sel.parent_indices,
                    tracker=tracker,
                    rng=rng,
                )

        assert before_snapshot is not None and final_snapshot is not None
        wall_time_s = time.perf_counter() - t0
        return ExaptationBurstResult(
            run_name=effective_run_name,
            target_concept=self.cfg.target_concept,
            source_concept=source_concept,
            is_from_scratch=is_from_scratch,
            config=self.cfg,
            before_snapshot=before_snapshot,
            final_snapshot=final_snapshot,
            snapshots=snapshots,
            history=history,
            wall_time_s=wall_time_s,
        )

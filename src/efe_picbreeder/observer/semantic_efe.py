"""Phase 10: EoT-Hardened Broad Goal-Free Semantic EFE Observer.

Fuses exact Multi-Scale RFF-BLR epistemic BALD in DINOv2 space with an
Expectation-Over-Transformations (EoT) + Ambiguity-Penalized CLIP pragmatic
prior across an expanded 64-concept concrete object vocabulary contrasted
against 10 abstract/texture controls (explicitly including symmetric geometric
mandala and colorful kaleidoscope patterns to block symmetry prompt-hijacking):

    u_broad(z) = tau^-1 log((1/K) sum_{k=1}^K exp(tau cos(z, t_k)))
               - tau^-1 log((1/A) sum_{a=1}^A exp(tau cos(z, t_a)))

    u_EoT(o_i) = (1/(V+1)) sum_{v=0}^V u_broad(z_clip(T_v(o_i)))
               - gamma_amb * Var_v[u_broad(z_clip(T_v(o_i)))]

    Score(o_i) = lambda_epi * tilde_I_t^{DINOv2}(o_i; theta) + lambda_prag * tilde_u_EoT(o_i)

where tilde denotes within-generation z-score standardization so epistemic and
pragmatic pressures stay balanced as Sigma_t contracts across generations.
Setting ``lambda_epi=0.0`` isolates pure pragmatic selection (no BALD epistemic
repulsion), and setting ``use_eot=False`` evaluates pragmatic utility on only
the single unperturbed CLIP view with ``gamma_amb=0.0`` (no EoT hardening).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.base import BaseObserver, ObserverScores
from efe_picbreeder.observer.exact_gp import ExactGpObserver
from efe_picbreeder.observer.rff_blr import RffBlrObserver

# ---------------------------------------------------------------------------
# Expanded 64-Concept Concrete Object Vocabulary & 10 Abstract Controls
# ---------------------------------------------------------------------------

CONCRETE_CONCEPT_PROMPTS_64: tuple[str, ...] = (
    # Original 24 Phase-9 concepts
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
    # 40 additional concrete silhouettes, fauna, flora, and iconic Picbreeder forms
    "an owl",
    "a dragonfly",
    "a turtle",
    "a frog",
    "a crab",
    "a starfish",
    "an octopus",
    "a whale",
    "a shark",
    "a seahorse",
    "a ladybug",
    "a bee",
    "a fox face",
    "a wolf face",
    "a lion face",
    "an elephant",
    "a rabbit",
    "a bat",
    "a dragon",
    "a ghost",
    "a robot face",
    "a teapot",
    "a cup",
    "a vase",
    "a bottle",
    "a bell",
    "a key",
    "a shield",
    "a sword",
    "a rocket",
    "an airplane",
    "a sailboat",
    "a house",
    "a lighthouse",
    "a guitar",
    "a violin",
    "a crescent moon",
    "a cactus",
    "a strawberry",
    "a pumpkin",
)

CONCRETE_CONCEPT_LABELS_64: tuple[str, ...] = (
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
    "owl",
    "dragonfly",
    "turtle",
    "frog",
    "crab",
    "starfish",
    "octopus",
    "whale",
    "shark",
    "seahorse",
    "ladybug",
    "bee",
    "fox face",
    "wolf face",
    "lion face",
    "elephant",
    "rabbit",
    "bat",
    "dragon",
    "ghost",
    "robot face",
    "teapot",
    "cup",
    "vase",
    "bottle",
    "bell",
    "key",
    "shield",
    "sword",
    "rocket",
    "airplane",
    "sailboat",
    "house",
    "lighthouse",
    "guitar",
    "violin",
    "moon",
    "cactus",
    "strawberry",
    "pumpkin",
)

ABSTRACT_CONTROL_PROMPTS_10: tuple[str, ...] = (
    "abstract colorful stripes",
    "a smooth color gradient",
    "random visual static noise",
    "blurry abstract texture",
    "a checkerboard pattern",
    "a solid blank color",
    "a symmetric geometric mandala",
    "a colorful kaleidoscope pattern",
    "concentric colorful circles",
    "abstract psychedelic swirl",
)

ABSTRACT_CONTROL_LABELS_10: tuple[str, ...] = (
    "stripes",
    "gradient",
    "static noise",
    "blurry texture",
    "checkerboard",
    "solid blank",
    "mandala",
    "kaleidoscope",
    "concentric circles",
    "psychedelic swirl",
)

assert len(CONCRETE_CONCEPT_PROMPTS_64) == 64
assert len(CONCRETE_CONCEPT_LABELS_64) == 64
assert len(ABSTRACT_CONTROL_PROMPTS_10) == 10
assert len(ABSTRACT_CONTROL_LABELS_10) == 10


def zscore_1d(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Within-generation standardization ``(x - mu) / (sigma + eps)`` with NaN/Inf safety.

    - Preserves ``float64`` precision when input is ``float64`` (otherwise ``float32``).
    - Computes mean and std strictly over finite entries so a single NaN/Inf never
      poisons the entire batch (VC-06 / Seam 1).
    - Assigns ``-inf`` to non-finite entries so downstream selection excludes them safely.
    """
    out_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    x = values.detach().to(dtype=out_dtype).reshape(-1)
    if x.numel() == 0:
        return x
    finite = torch.isfinite(x)
    if bool(finite.all().item()):
        mean = x.mean()
        std = x.std(unbiased=False)
        return torch.where(std <= eps, torch.zeros_like(x), (x - mean) / (std + eps))
    if not bool(finite.any().item()):
        return torch.zeros_like(x)
    x_fin = x[finite]
    mean = x_fin.mean()
    std = x_fin.std(unbiased=False)
    z_fin = torch.where(std <= eps, torch.zeros_like(x_fin), (x_fin - mean) / (std + eps))
    out = torch.full_like(x, float("-inf"))
    out[finite] = z_fin
    return out


def compute_broad_log_odds(
    z_clip: torch.Tensor,
    object_text_embeds: torch.Tensor,
    abstract_text_embeds: torch.Tensor,
    tau: float = 20.0,
) -> dict[str, torch.Tensor]:
    """Compute broad object-vs-abstract CLIP log-odds ``u_broad`` and margins.

    Supports arbitrary leading batch dimensions (e.g. ``(B, D)`` or ``(B, V, D)``).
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
        raise ValueError("object_text_embeds and abstract_text_embeds must be non-empty.")

    obj_sims = torch.matmul(z, t_obj.T)  # (..., K)
    abs_sims = torch.matmul(z, t_abs.T)  # (..., A)

    max_obj_sim, best_obj_idx = obj_sims.max(dim=-1)
    max_abs_sim, best_abs_idx = abs_sims.max(dim=-1)
    margin = max_obj_sim - max_abs_sim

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
        "margin": margin,
        "u_broad": u_broad,
    }


def compute_eot_pragmatic_utility(
    clip_view_embeds: torch.Tensor,
    object_text_embeds: torch.Tensor,
    abstract_text_embeds: torch.Tensor,
    tau: float = 20.0,
    gamma_amb: float = 50.0,
) -> dict[str, torch.Tensor]:
    """Compute EoT + Ambiguity-Penalized CLIP pragmatic utility across views.

    Args:
        clip_view_embeds: ``(B, V_total, D)`` (or ``(B, D)`` treated as ``V_total=1``)
            CLIP embeddings across unperturbed and spatial-jitter views.
        object_text_embeds: ``(K, D)`` concrete object text prototypes (default K=64).
        abstract_text_embeds: ``(A, D)`` abstract control text prototypes (default A=10).
        tau: Inverse temperature for smooth log-sum-exp log-odds (default 20.0).
        gamma_amb: Variance penalty coefficient ``gamma_amb >= 0`` penalizing
            phase-fragile / high-ambiguity perturbations.

    Returns:
        Dict with ``u_eot``, ``u_mean``, ``u_var``, ``u_views``, ``eot_margin``,
        ``margin_views``, ``obj_sims_mean``, ``abs_sims_mean``, ``best_obj_idx``,
        ``max_obj_sim``, ``max_abs_sim``.
    """
    if gamma_amb < 0.0:
        raise ValueError(f"gamma_amb must be non-negative, got {gamma_amb}")
    if clip_view_embeds.ndim == 2:
        views = clip_view_embeds.unsqueeze(1)
    elif clip_view_embeds.ndim == 3:
        views = clip_view_embeds
    else:
        raise ValueError(f"Expected 2D or 3D clip_view_embeds, got shape {tuple(clip_view_embeds.shape)}")

    out = compute_broad_log_odds(
        z_clip=views,
        object_text_embeds=object_text_embeds,
        abstract_text_embeds=abstract_text_embeds,
        tau=tau,
    )
    u_views = out["u_broad"]  # (B, V_total)
    u_mean = u_views.mean(dim=1)  # (B,)
    if u_views.shape[1] > 1:
        u_var = u_views.var(dim=1, unbiased=False)
    else:
        u_var = torch.zeros_like(u_mean)
    u_eot = u_mean - float(gamma_amb) * u_var

    margin_views = out["margin"]  # (B, V_total)
    obj_sims_mean = out["obj_sims"].mean(dim=1)  # (B, K)
    abs_sims_mean = out["abs_sims"].mean(dim=1)  # (B, A)
    max_obj_sim, best_obj_idx = obj_sims_mean.max(dim=-1)
    max_abs_sim, _ = abs_sims_mean.max(dim=-1)
    # Canonical view-consistent EoT margin (VC-10 / VE-05):
    # For every concept k, margin_eot(k) = mean_v[cos(z_v, t_k) - max_a cos(z_v, t_a)]
    #                                    = mean_v[cos(z_v, t_k)] - mean_v[max_a cos(z_v, t_a)].
    # Prevents view-flipping object inflation (VC-10) AND eliminates Jensen's inequality
    # mismatch against burst target_margin (VE-05): when best_obj_idx == k, both agree exactly.
    max_abs_view_mean = out["max_abs_sim"].mean(dim=1)  # (B,)
    concept_eot_margins = obj_sims_mean - max_abs_view_mean.unsqueeze(-1)  # (B, K)
    eot_margin = max_obj_sim - max_abs_view_mean  # (B,)

    return {
        "u_eot": u_eot,
        "u_mean": u_mean,
        "u_var": u_var,
        "u_views": u_views,
        "eot_margin": eot_margin,
        "concept_eot_margins": concept_eot_margins,
        "max_abs_view_mean": max_abs_view_mean,
        "margin_views": margin_views,
        "obj_sims_mean": obj_sims_mean,
        "abs_sims_mean": abs_sims_mean,
        "best_obj_idx": best_obj_idx,
        "max_obj_sim": max_obj_sim,
        "max_abs_sim": max_abs_sim,
    }


class CLIPTextEncoderCache:
    """Shared frozen CLIP text-only encoder with per-prompt embedding cache.

    Loads ``CLIPTextModelWithProjection`` + ``CLIPTokenizer`` (omitting the vision
    tower entirely, saving ~350 MB RAM/VRAM per load) and keeps the text tower on CPU
    between calls so ~250 MB of GPU VRAM is never permanently pinned (VC-19), caching
    L2-normalized CPU text embeddings across repeated concept/template queries.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cpu",
    ) -> None:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        self.model_name = str(model_name)
        # Keep frozen static text encoding on CPU to avoid permanently pinning ~250 MB VRAM (VC-19)
        self.device = torch.device("cpu")
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_name)
        self.model = CLIPTextModelWithProjection.from_pretrained(self.model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.to(self.device)
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_texts(self, prompts: Sequence[str]) -> torch.Tensor:
        """Encode ``prompts`` into L2-normalized ``(K, D)`` float32 CPU tensors."""
        prompt_list = [str(p) for p in prompts]
        if not prompt_list:
            raise ValueError("prompts must be non-empty.")
        missing = [p for p in dict.fromkeys(prompt_list) if p not in self._cache]
        if missing:
            inputs = self.tokenizer(
                missing,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**inputs)
            feats = out.text_embeds if hasattr(out, "text_embeds") else out[0]
            feats_norm = F.normalize(feats.float(), p=2, dim=-1, eps=1e-12).detach().cpu()
            for idx, text in enumerate(missing):
                self._cache[text] = feats_norm[idx]
        return torch.stack([self._cache[p] for p in prompt_list], dim=0)


_GLOBAL_CLIP_TEXT_CACHE: dict[tuple[str, str], CLIPTextEncoderCache] = {}


def get_clip_text_encoder_cache(
    model_name: str = "openai/clip-vit-base-patch32",
    device: str | torch.device = "cpu",
) -> CLIPTextEncoderCache:
    """Return a process-wide cached ``CLIPTextEncoderCache`` for ``model_name`` (CPU-resident)."""
    # Canonicalize to CPU key so 'cuda', 'cuda:0', and 'cpu' share one cache with 0 GPU VRAM pinned
    key = (str(model_name), "cpu")
    cache = _GLOBAL_CLIP_TEXT_CACHE.get(key)
    if cache is None:
        cache = CLIPTextEncoderCache(model_name=model_name, device="cpu")
        _GLOBAL_CLIP_TEXT_CACHE[key] = cache
    return cache


@torch.no_grad()
def encode_clip_text_prototypes(
    prompts: Sequence[str],
    model_name: str = "openai/clip-vit-base-patch32",
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Encode a list of text prompts with frozen text-only CLIP into ``(K, D)`` unit vectors."""
    cache = get_clip_text_encoder_cache(model_name=model_name, device=device)
    return cache.encode_texts(prompts)


def _extract_dino_subbatch(batch: EncodedBatch, dino_dim: int) -> EncodedBatch:
    """Extract L2-normalized DINOv2 embeddings and DINOv2 spatial-jitter variance."""
    z_dino = F.normalize(batch.embeddings[:, :dino_dim].float(), p=2, dim=-1, eps=1e-12)
    dino_views: torch.Tensor | None = None
    dino_jitter: torch.Tensor | None = None

    if batch.view_embeddings is not None:
        dino_views = F.normalize(
            batch.view_embeddings[:, :, :dino_dim].float(), p=2, dim=-1, eps=1e-12
        )
        z_mean = dino_views.mean(dim=1, keepdim=True)
        dino_jitter = (dino_views - z_mean).pow(2).sum(dim=-1).mean(dim=1).clamp_min(0.0)
    elif batch.jitter_var is not None:
        dino_jitter = batch.jitter_var

    return EncodedBatch(
        embeddings=z_dino,
        jitter_var=dino_jitter,
        view_embeddings=dino_views,
    )


def _extract_clip_view_embeddings(
    batch: EncodedBatch, dino_dim: int, clip_dim: int
) -> torch.Tensor:
    """Extract ``(B, V_total, clip_dim)`` L2-normalized CLIP view embeddings."""
    total_dim = int(
        batch.view_embeddings.shape[-1]
        if batch.view_embeddings is not None
        else batch.embeddings.shape[-1]
    )
    if total_dim < dino_dim + clip_dim:
        raise ValueError(
            f"Expected concatenated embedding dim >= {dino_dim + clip_dim} "
            f"(dino_dim={dino_dim} + clip_dim={clip_dim}), got {total_dim}."
        )
    if batch.view_embeddings is not None:
        raw = batch.view_embeddings[:, :, dino_dim : dino_dim + clip_dim].float()
    else:
        raw = batch.embeddings[:, dino_dim : dino_dim + clip_dim].float().unsqueeze(1)
    return F.normalize(raw, p=2, dim=-1, eps=1e-12)


@dataclass
class EoTSemanticBatchDetails:
    """Per-candidate semantic and epistemic diagnostics from ``EoTSemanticEfeObserver``."""

    scores: ObserverScores
    raw_bald: torch.Tensor
    u_eot: torch.Tensor
    u_mean: torch.Tensor
    u_var: torch.Tensor
    eot_margin: torch.Tensor
    best_concept_idx: torch.Tensor
    best_concept_labels: list[str]
    max_obj_sim: torch.Tensor
    max_abs_sim: torch.Tensor
    dino_embeddings: torch.Tensor
    clip_embeddings: torch.Tensor
    obj_sims_mean: torch.Tensor | None = None
    abs_sims_mean: torch.Tensor | None = None
    clip_view_embeddings: torch.Tensor | None = None
    concept_eot_margins: torch.Tensor | None = None


class EoTSemanticEfeObserver(BaseObserver):
    """EoT-Hardened Broad Goal-Free Semantic EFE Observer.

    Fuses Multi-Scale RFF-BLR epistemic BALD in DINOv2 space with an
    Expectation-Over-Transformations (EoT) + Ambiguity-Penalized CLIP pragmatic
    prior over 64 concrete object concepts contrasted against 10 abstract controls:

        u_EoT(o_i) = mean_v[u_broad(z_clip(T_v(o_i)))]
                   - gamma_amb * Var_v[u_broad(z_clip(T_v(o_i)))]

        Score(o_i) = lambda_epi * zscore(I_t^{DINOv2}(o_i; theta))
                   + lambda_prag * zscore(u_EoT(o_i))

    With ``epistemic_kernel="exact"`` the epistemic term comes from :class:`ExactGpObserver`, the same
    kernel, prior and noise without the random-feature approximation (``observer.epistemic_kernel``).
    ``rff_observer`` holds the epistemic observer in either case.
    """

    def __init__(
        self,
        object_text_embeds: torch.Tensor,
        abstract_text_embeds: torch.Tensor,
        concept_labels: Sequence[str] = CONCRETE_CONCEPT_LABELS_64,
        abstract_labels: Sequence[str] = ABSTRACT_CONTROL_LABELS_10,
        dino_dim: int = 384,
        clip_dim: int = 512,
        lambda_prag: float = 1.0,
        tau: float = 20.0,
        gamma_amb: float = 50.0,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 2.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
        lambda_epi: float = 1.0,
        use_eot: bool = True,
        epistemic_kernel: str = "rff",
    ) -> None:
        if epistemic_kernel not in ("rff", "exact"):
            raise ValueError(f"epistemic_kernel must be 'rff' or 'exact', got {epistemic_kernel!r}")
        self.epistemic_kernel = epistemic_kernel
        self.dino_dim = int(dino_dim)
        self.lambda_epi = float(lambda_epi)
        self.lambda_prag = float(lambda_prag)
        self.use_eot = bool(use_eot)
        self.tau = float(tau)
        self.gamma_amb = float(gamma_amb)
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
        self.concept_labels = (
            tuple(concept_labels)
            if len(concept_labels) == int(self.object_text_embeds.shape[0])
            else tuple(f"concept_{i}" for i in range(int(self.object_text_embeds.shape[0])))
        )
        self.abstract_labels = (
            tuple(abstract_labels)
            if len(abstract_labels) == int(self.abstract_text_embeds.shape[0])
            else tuple(f"abstract_{i}" for i in range(int(self.abstract_text_embeds.shape[0])))
        )

        self.rff_observer: RffBlrObserver | ExactGpObserver
        if epistemic_kernel == "exact":
            self.rff_observer = ExactGpObserver(
                embed_dim=self.dino_dim,
                lengthscales=lengthscales,
                prior_precision=prior_precision,
                sigma0_sq=sigma0_sq,
                alpha_jit=alpha_jit,
                device=self.device,
            )
        else:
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
        self.last_details: EoTSemanticBatchDetails | None = None

    @classmethod
    def from_clip_model(
        cls,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        object_prompts: Sequence[str] = CONCRETE_CONCEPT_PROMPTS_64,
        concept_labels: Sequence[str] = CONCRETE_CONCEPT_LABELS_64,
        abstract_prompts: Sequence[str] = ABSTRACT_CONTROL_PROMPTS_10,
        abstract_labels: Sequence[str] = ABSTRACT_CONTROL_LABELS_10,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> "EoTSemanticEfeObserver":
        """Build an ``EoTSemanticEfeObserver`` by encoding text prototypes from CLIP."""
        obj_list = list(object_prompts)
        abs_list = list(abstract_prompts)
        all_embeds = encode_clip_text_prototypes(
            obj_list + abs_list,
            model_name=clip_model_name,
            device=device,
        )
        obj_embeds = all_embeds[: len(obj_list)]
        abs_embeds = all_embeds[len(obj_list) :]
        return cls(
            object_text_embeds=obj_embeds,
            abstract_text_embeds=abs_embeds,
            concept_labels=concept_labels,
            abstract_labels=abstract_labels,
            clip_dim=int(obj_embeds.shape[-1]),
            device=device,
            **kwargs,
        )

    @torch.no_grad()
    def preseed(self, trivial_batch: EncodedBatch) -> dict[str, float]:
        """Pre-condition the internal DINOv2 RFF-BLR observer on trivial stimuli."""
        dino_batch = _extract_dino_subbatch(trivial_batch, self.dino_dim)
        return self.rff_observer.preseed(dino_batch)

    @torch.no_grad()
    def score_split(
        self,
        dino_batch: EncodedBatch | None,
        clip_views: torch.Tensor,
        out_device: torch.device | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> EoTSemanticBatchDetails:
        """Score pre-split DINOv2 and CLIP view embeddings without redundant backbone passes.

        When ``self.lambda_epi == 0.0`` and ``dino_batch is None``, skips the DINOv2
        RFF-BLR forward pass entirely (callers can lazily encode only selected winners
        for archive telemetry).
        """
        if clip_views.ndim == 2:
            clip_views_3d = clip_views.unsqueeze(1)
        elif clip_views.ndim == 3:
            clip_views_3d = clip_views
        else:
            raise ValueError(
                f"Expected 2D or 3D clip_views, got shape {tuple(clip_views.shape)}"
            )
        clip_views_norm = F.normalize(clip_views_3d.float(), p=2, dim=-1, eps=1e-12)
        batch_size = int(clip_views_norm.shape[0])

        resolved_device = (
            out_device
            if out_device is not None
            else (dino_batch.embeddings.device if dino_batch is not None else clip_views_norm.device)
        )
        resolved_dtype = (
            out_dtype
            if out_dtype is not None
            else (dino_batch.embeddings.dtype if dino_batch is not None else clip_views_norm.dtype)
        )

        if dino_batch is not None:
            rff_scores = self.rff_observer.score(dino_batch)
            raw_bald = rff_scores.score.detach().to(device=self.device, dtype=torch.float32)
            epistemic_t = rff_scores.epistemic.to(device=resolved_device, dtype=resolved_dtype)
            aleatoric_t = rff_scores.aleatoric.to(device=resolved_device, dtype=resolved_dtype)
            dino_embs_cpu = dino_batch.embeddings.detach().float().cpu()
        else:
            if self.lambda_epi != 0.0:
                raise ValueError("dino_batch must be provided when lambda_epi != 0.0.")
            raw_bald = torch.zeros(batch_size, device=self.device, dtype=torch.float32)
            epistemic_t = torch.zeros(batch_size, device=resolved_device, dtype=resolved_dtype)
            aleatoric_t = torch.zeros(batch_size, device=resolved_device, dtype=resolved_dtype)
            dino_embs_cpu = torch.zeros((batch_size, self.dino_dim), dtype=torch.float32)

        if self.use_eot:
            prag_views = clip_views_norm
            effective_gamma_amb = self.gamma_amb
        else:
            # Ablation mode: evaluate pragmatic score on only the single unperturbed view
            prag_views = clip_views_norm[:, :1, :]
            effective_gamma_amb = 0.0

        eot_out = compute_eot_pragmatic_utility(
            clip_view_embeds=prag_views.to(self.device),
            object_text_embeds=self.object_text_embeds,
            abstract_text_embeds=self.abstract_text_embeds,
            tau=self.tau,
            gamma_amb=effective_gamma_amb,
        )

        u_eot = eot_out["u_eot"].detach().to(device=self.device, dtype=torch.float32)
        u_mean = eot_out["u_mean"].detach().to(device=self.device, dtype=torch.float32)
        u_var = eot_out["u_var"].detach().to(device=self.device, dtype=torch.float32)
        eot_margin = eot_out["eot_margin"].detach().to(device=self.device, dtype=torch.float32)

        if self.lambda_epi == 0.0 and self.lambda_prag == 0.0:
            neg_efe = torch.zeros_like(u_eot)
        elif self.lambda_epi == 0.0:
            u_eot_z = zscore_1d(u_eot)
            neg_efe = self.lambda_prag * u_eot_z
        elif self.lambda_prag == 0.0:
            bald_z = zscore_1d(raw_bald)
            neg_efe = self.lambda_epi * bald_z
        else:
            bald_z = zscore_1d(raw_bald)
            u_eot_z = zscore_1d(u_eot)
            neg_efe = self.lambda_epi * bald_z + self.lambda_prag * u_eot_z

        best_idx = eot_out["best_obj_idx"].detach().cpu()
        best_labels = [self.concept_labels[int(i)] for i in best_idx.tolist()]

        # VC-19: Batch all scalar telemetry into one device-to-host transfer (with finite masking)
        if batch_size > 0:
            fin_bald = raw_bald[torch.isfinite(raw_bald)]
            fin_u_eot = u_eot[torch.isfinite(u_eot)]
            fin_u_mean = u_mean[torch.isfinite(u_mean)]
            fin_u_var = u_var[torch.isfinite(u_var)]
            fin_margin = eot_margin[torch.isfinite(eot_margin)]
            z0 = torch.zeros((), device=self.device, dtype=torch.float32)
            stats_vec = torch.stack(
                [
                    fin_bald.mean() if fin_bald.numel() else z0,
                    fin_bald.max() if fin_bald.numel() else z0,
                    fin_u_eot.mean() if fin_u_eot.numel() else z0,
                    fin_u_eot.max() if fin_u_eot.numel() else z0,
                    fin_u_mean.mean() if fin_u_mean.numel() else z0,
                    fin_u_var.mean() if fin_u_var.numel() else z0,
                    fin_u_var.max() if fin_u_var.numel() else z0,
                    fin_margin.mean() if fin_margin.numel() else z0,
                    fin_margin.max() if fin_margin.numel() else z0,
                    (fin_margin > 0.0).float().mean() if fin_margin.numel() else z0,
                ]
            ).detach().cpu().tolist()
        else:
            stats_vec = [0.0] * 10

        self._last_stats = {
            "raw_bald_mean": float(stats_vec[0]),
            "raw_bald_max": float(stats_vec[1]),
            "u_eot_mean": float(stats_vec[2]),
            "u_eot_max": float(stats_vec[3]),
            "u_mean_mean": float(stats_vec[4]),
            "u_var_mean": float(stats_vec[5]),
            "u_var_max": float(stats_vec[6]),
            "pop_eot_margin_mean": float(stats_vec[7]),
            "pop_eot_margin_max": float(stats_vec[8]),
            "pop_positive_margin_frac": float(stats_vec[9]),
        }

        obs_scores = ObserverScores(
            score=neg_efe.to(device=resolved_device, dtype=resolved_dtype),
            epistemic=epistemic_t,
            aleatoric=aleatoric_t,
        )
        details = EoTSemanticBatchDetails(
            scores=obs_scores,
            raw_bald=raw_bald.cpu(),
            u_eot=u_eot.cpu(),
            u_mean=u_mean.cpu(),
            u_var=u_var.cpu(),
            eot_margin=eot_margin.cpu(),
            best_concept_idx=best_idx,
            best_concept_labels=best_labels,
            max_obj_sim=eot_out["max_obj_sim"].detach().float().cpu(),
            max_abs_sim=eot_out["max_abs_sim"].detach().float().cpu(),
            dino_embeddings=dino_embs_cpu,
            clip_embeddings=clip_views_norm[:, 0, :].detach().float().cpu(),
            obj_sims_mean=eot_out["obj_sims_mean"].detach().float().cpu(),
            abs_sims_mean=eot_out["abs_sims_mean"].detach().float().cpu(),
            clip_view_embeddings=prag_views.detach().float().cpu(),
            concept_eot_margins=eot_out["concept_eot_margins"].detach().float().cpu(),
        )
        self.last_details = details
        return details

    @torch.no_grad()
    def score_detailed(self, batch: EncodedBatch) -> EoTSemanticBatchDetails:
        """Score a batch and return full per-candidate epistemic & EoT semantic diagnostics."""
        dino_batch = _extract_dino_subbatch(batch, self.dino_dim)
        clip_views = _extract_clip_view_embeddings(batch, self.dino_dim, self.clip_dim)
        return self.score_split(
            dino_batch=dino_batch,
            clip_views=clip_views,
            out_device=batch.embeddings.device,
            out_dtype=batch.embeddings.dtype,
        )

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Compute combined z-scored EoT Semantic EFE score."""
        return self.score_detailed(batch).scores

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
            "lambda_epi": self.lambda_epi,
            "lambda_prag": self.lambda_prag,
            "use_eot": self.use_eot,
            "tau": self.tau,
            "gamma_amb": self.gamma_amb,
            "concept_labels": list(self.concept_labels),
            "abstract_labels": list(self.abstract_labels),
            "object_text_embeds": self.object_text_embeds.detach().cpu(),
            "abstract_text_embeds": self.abstract_text_embeds.detach().cpu(),
            "epistemic_kernel": self.epistemic_kernel,
            "rff_observer": self.rff_observer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        stored_kernel = str(state.get("epistemic_kernel", "rff"))
        if stored_kernel != self.epistemic_kernel:
            raise ValueError(f"The state was saved with epistemic_kernel={stored_kernel!r}, this observer uses {self.epistemic_kernel!r}.")
        self.dino_dim = int(state["dino_dim"])
        self.clip_dim = int(state["clip_dim"])
        self.lambda_epi = float(state.get("lambda_epi", 1.0))
        self.lambda_prag = float(state["lambda_prag"])
        self.use_eot = bool(state.get("use_eot", True))
        self.tau = float(state["tau"])
        self.gamma_amb = float(state["gamma_amb"])
        if "concept_labels" in state:
            self.concept_labels = tuple(state["concept_labels"])
        if "abstract_labels" in state:
            self.abstract_labels = tuple(state["abstract_labels"])
        if "object_text_embeds" in state:
            self.object_text_embeds = state["object_text_embeds"].to(
                device=self.device, dtype=torch.float32
            )
        if "abstract_text_embeds" in state:
            self.abstract_text_embeds = state["abstract_text_embeds"].to(
                device=self.device, dtype=torch.float32
            )
        self.rff_observer.load_state_dict(state["rff_observer"])
        self._last_stats = {}
        self.last_details = None

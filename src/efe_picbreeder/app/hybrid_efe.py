"""Hybrid Active Inference Picbreeder session (Phase 7B).

Combines the exact Multi-Scale RFF-BLR epistemic BALD value ``I_t(o_i; theta)``
with a human-click pragmatic preference prior ``C`` (L2-normalized embeddings
of user-liked images):

    Score(o_i) = tilde_I_t(o_i; theta) + lambda_prag * tilde_u_C(o_i)

where:
    u_C(o_i) = max_{z* in C} <z_i, z*>   (or mean cosine similarity when agg="mean")
    tilde_I_t and tilde_u_C are z-scored within each generation
    lambda_prag in [0, 3] is a live user slider (0 = pure autonomous EFE).
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from efe_picbreeder.config import (
    CPPNConfig,
    EncoderConfig,
    NEATConfig,
    ObserverConfig,
    SelectionConfig,
    resolve_device,
)
from efe_picbreeder.cppn import (
    CPPNRenderer,
    Genome,
    InnovationTracker,
    Speciator,
    boltzmann_select,
    create_initial_genome,
    reproduce_population,
)
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.encoder.pixel import PixelEncoder
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.semantic_efe import zscore_1d


def _validate_finite_lambda(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("lambda_prag must be a finite number, not bool.")
    lam = float(value)
    if not math.isfinite(lam):
        raise ValueError(f"lambda_prag must be finite, got {value!r}.")
    return float(max(0.0, min(3.0, lam)))


def _zscore_1d(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Within-generation standardization ``(x - mu) / (sigma + eps)`` with NaN/Inf safety."""
    return zscore_1d(x.detach().to(dtype=torch.float32, device="cpu"), eps=eps)


@dataclass
class HybridScoreBreakdown:
    """Per-candidate breakdown of epistemic, pragmatic, and combined hybrid scores."""

    bald_raw: torch.Tensor        # (N,) raw epistemic BALD I_t(o_i; theta)
    bald_z: torch.Tensor          # (N,) within-gen z-scored BALD
    pragmatic_raw: torch.Tensor   # (N,) u_C(o_i) in [-1, 1] (zeros if C is empty)
    pragmatic_z: torch.Tensor     # (N,) within-gen z-scored u_C (zeros if C is empty)
    hybrid_score: torch.Tensor    # (N,) tilde_I_t + lambda_prag * tilde_u_C
    lambda_prag: float


def compute_hybrid_scores(
    bald_raw: torch.Tensor,
    embeddings: torch.Tensor,
    preference_embeddings: torch.Tensor | None,
    lambda_prag: float = 1.0,
    agg: str = "max",
    eps: float = 1e-8,
) -> HybridScoreBreakdown:
    """Compute exact Hybrid Active Inference scores for a generation.

    Args:
        bald_raw: ``(N,)`` epistemic BALD values ``I_t(o_i; theta)``.
        embeddings: ``(N, d)`` candidate embeddings (L2-normalized internally).
        preference_embeddings: Optional ``(K, d)`` user-liked embeddings ``C``.
        lambda_prag: Pragmatic weight in ``[0, 3]``.
        agg: Aggregation over preference set ``C``: ``"max"`` (default) or ``"mean"``.
        eps: Numerical stability epsilon for z-scoring.

    Returns:
        ``HybridScoreBreakdown`` with raw, z-scored, and combined tensors on CPU.
    """
    lam = _validate_finite_lambda(lambda_prag)
    bald = bald_raw.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    bald_z = _zscore_1d(bald, eps=eps)
    n = bald.numel()

    if preference_embeddings is None or preference_embeddings.numel() == 0:
        prag_raw = torch.zeros(n, dtype=torch.float32)
        prag_z = torch.zeros(n, dtype=torch.float32)
    else:
        z = F.normalize(embeddings.detach().to(dtype=torch.float32, device="cpu"), p=2, dim=-1)
        c = F.normalize(preference_embeddings.detach().to(dtype=torch.float32, device="cpu"), p=2, dim=-1)
        if c.ndim == 1:
            c = c.unsqueeze(0)
        sims = z @ c.T  # (N, K)
        if agg == "max":
            prag_raw = sims.max(dim=-1).values
        elif agg == "mean":
            prag_raw = sims.mean(dim=-1)
        else:
            raise ValueError(f"Unsupported pragmatic aggregation {agg!r}; expected 'max' or 'mean'.")
        prag_z = _zscore_1d(prag_raw, eps=eps)

    # H3: Guard 0.0 * -inf = NaN and propagate non-finite entries cleanly to -inf.
    if lam == 0.0:
        hybrid = torch.where(
            torch.isfinite(bald_z),
            bald_z,
            torch.full_like(bald_z, float("-inf")),
        )
    else:
        both_finite = torch.isfinite(bald_z) & torch.isfinite(prag_z)
        hybrid = torch.where(
            both_finite,
            bald_z + lam * prag_z,
            torch.full_like(bald_z, float("-inf")),
        )
    return HybridScoreBreakdown(
        bald_raw=bald,
        bald_z=bald_z,
        pragmatic_raw=prag_raw,
        pragmatic_z=prag_z,
        hybrid_score=hybrid,
        lambda_prag=lam,
    )


def tensor_to_png_bytes(img_chw: torch.Tensor) -> bytes:
    """Convert a ``(3, H, W)`` float tensor in ``[0, 1]`` to PNG bytes."""
    arr = (
        img_chw.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    pil_img = Image.fromarray(np.ascontiguousarray(arr), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _make_trivial_stimuli(
    render_size: int = 112,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> torch.Tensor:
    """Create 16 trivial stimuli (solid colors, linear ramps, IID white noise) in ``[0, 1]``."""
    dev = torch.device(device)
    h = w = int(render_size)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    stimuli: list[torch.Tensor] = []

    for r, g, b in (
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ):
        img = torch.empty((3, h, w), dtype=torch.float32)
        img[0].fill_(r)
        img[1].fill_(g)
        img[2].fill_(b)
        stimuli.append(img)

    xs = torch.linspace(0.0, 1.0, w, dtype=torch.float32).view(1, 1, w).expand(3, h, w)
    ys = torch.linspace(0.0, 1.0, h, dtype=torch.float32).view(1, h, 1).expand(3, h, w)
    stimuli.extend([xs.clone(), ys.clone(), 0.5 * (xs + ys), 0.5 * ((1.0 - xs) + ys)])

    for _ in range(3):
        stimuli.append(torch.rand((3, h, w), generator=gen, dtype=torch.float32))
    for _ in range(3):
        noise = (0.5 + 0.25 * torch.randn((3, h, w), generator=gen, dtype=torch.float32)).clamp(0.0, 1.0)
        stimuli.append(noise)

    return torch.stack(stimuli, dim=0).to(dev)


class HybridEfeSession:
    """Interactive Hybrid Human + EFE-Picbreeder evolutionary session.

    Lazy-loads the perceptual encoder (DINOv2 by default, or fast ``"pixel"``
    encoder for unit tests / lightweight CPU usage) on first initialization and
    maintains an exact online ``RffBlrObserver`` plus the user's pragmatic
    preference bank ``C``.
    """

    def __init__(
        self,
        pop_size: int = 12,
        num_parents: int = 4,
        render_size: int = 112,
        color_mode: str = "rgb",
        encoder_backend: str = "dinov2",
        model_name: str = "facebook/dinov2-small",
        device: str = "auto",
        seed: int = 42,
        lambda_prag: float = 1.0,
        pragmatic_agg: str = "max",
        preseed_trivial: bool = True,
        rff_dim: int = 1024,
        encoder: BaseEncoder | None = None,
    ) -> None:
        self.pop_size = int(pop_size)
        self.num_parents = int(min(num_parents, pop_size))
        self.render_size = int(render_size)
        self.color_mode = str(color_mode)
        self.encoder_backend = str(encoder_backend).lower()
        self.model_name = str(model_name)
        self.device = resolve_device(device)
        self.seed = int(seed)
        self.lambda_prag = _validate_finite_lambda(lambda_prag)
        self.pragmatic_agg = str(pragmatic_agg)
        self.preseed_trivial = bool(preseed_trivial)
        self.rff_dim = int(rff_dim)

        self.cppn_cfg = CPPNConfig(
            render_size=self.render_size,
            color_mode=self.color_mode,
        )
        self.neat_cfg = NEATConfig(
            elitism=min(2, self.num_parents),
            target_species=4,
        )
        self.selection_cfg = SelectionConfig(
            mode="boltzmann",
            num_parents=self.num_parents,
            beta=2.2,
            adaptive_beta=False,
        )
        self.encoder_cfg = EncoderConfig(
            backend=self.encoder_backend,
            model_name=self.model_name,
            jitter_views=2,
            jitter_max_shift_px=1.0,
            alpha_jit=2.0,
        )
        self.observer_cfg = ObserverConfig(
            kind="rff_blr",
            rff_dim=self.rff_dim,
            preseed_trivial=self.preseed_trivial,
            sigma0_sq=0.05,
        )

        self.encoder: BaseEncoder | None = encoder
        self.renderer: CPPNRenderer | None = None
        self.observer: RffBlrObserver | None = None
        self.tracker: InnovationTracker | None = None
        self.speciator: Speciator | None = None

        self.rng = random.Random(self.seed)
        self.torch_gen = torch.Generator(device="cpu").manual_seed(self.seed + 101)

        self.initialized: bool = False
        self.generation: int = 0
        self.population: list[Genome] = []
        self._current_images: torch.Tensor | None = None
        self._current_encoded: EncodedBatch | None = None
        self._current_obs_scores: Any = None

        # User pragmatic preference bank C (list of (d,) L2-normalized CPU tensors)
        self._preference_embs: list[torch.Tensor] = []
        self._preference_genome_ids: set[int] = set()
        self.starred_indices: set[int] = set()
        self.history: list[dict[str, Any]] = []

    def _build_encoder_lazy(self) -> BaseEncoder:
        if self.encoder is not None:
            return self.encoder
        if self.encoder_backend == "dinov2":
            from efe_picbreeder.encoder.dinov2 import DINOv2Encoder

            self.encoder = DINOv2Encoder(
                model_name=self.model_name,
                device=self.device,
                pooling=self.encoder_cfg.dinov2_pool,
                use_amp_bf16=self.encoder_cfg.use_amp_bf16,
                cpu_bf16=self.encoder_cfg.cpu_bf16,
            )
        elif self.encoder_backend == "pixel":
            # H2: RFF-BLR expects L2-normalized unit-sphere embeddings.
            self.encoder = PixelEncoder(
                target_size=16,
                device=self.device,
                normalize=True,
            )
        else:
            raise ValueError(
                f"Unsupported encoder_backend={self.encoder_backend!r}; expected 'dinov2' or 'pixel'."
            )
        return self.encoder

    def _encode(self, images: torch.Tensor) -> EncodedBatch:
        assert self.encoder is not None
        if (
            self.encoder_cfg.alpha_jit > 0.0
            and self.encoder_cfg.jitter_views >= 1
            and self.encoder_cfg.jitter_max_shift_px > 0.0
        ):
            return self.encoder.encode_with_jitter(
                images,
                num_views=self.encoder_cfg.jitter_views,
                max_shift_px=self.encoder_cfg.jitter_max_shift_px,
            )
        return self.encoder.encode_with_jitter(images, num_views=1, max_shift_px=0.0)

    def ensure_initialized(self) -> None:
        """Lazy-load encoder, initialize RFF-BLR observer, and evaluate Generation 0."""
        if self.initialized:
            return
        self._build_encoder_lazy()
        self.renderer = CPPNRenderer(self.cppn_cfg, device=self.device)
        self._reset_evolution_state(seed=self.seed)
        self.initialized = True

    def _reset_evolution_state(self, seed: int) -> None:
        assert self.encoder is not None
        assert self.renderer is not None
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.torch_gen = torch.Generator(device="cpu").manual_seed(self.seed + 101)
        self.tracker = InnovationTracker(
            initial_node_id=self.cppn_cfg.num_inputs + self.cppn_cfg.num_outputs
        )
        self.speciator = Speciator(self.neat_cfg)
        self.observer = RffBlrObserver(
            embed_dim=self.encoder.dim,
            num_features=self.observer_cfg.rff_dim,
            lengthscales=self.observer_cfg.rff_lengthscales,
            prior_precision=self.observer_cfg.prior_precision,
            sigma0_sq=self.observer_cfg.sigma0_sq,
            alpha_jit=self.encoder_cfg.alpha_jit,
            cholesky_refresh_interval=self.observer_cfg.cholesky_refresh_interval,
            seed=self.seed,
            device=self.device,
        )
        if self.preseed_trivial:
            trivial = _make_trivial_stimuli(
                render_size=self.render_size,
                device=self.device,
                seed=self.seed,
            )
            self.observer.preseed(self._encode(trivial))

        self.generation = 0
        self._preference_embs.clear()
        self._preference_genome_ids.clear()
        self.starred_indices.clear()
        self.history.clear()

        self.population = [
            create_initial_genome(self.cppn_cfg, self.tracker, self.rng)
            for _ in range(self.pop_size)
        ]
        assert self.speciator is not None
        self.speciator.speciate(self.population, self.rng)
        self._evaluate_current_population()

    def _evaluate_current_population(self) -> None:
        assert self.renderer is not None
        assert self.observer is not None
        images = self.renderer.render_batch(self.population, render_size=self.render_size)
        encoded = self._encode(images)
        obs_scores = self.observer.score(encoded)
        self._current_images = images.detach().cpu()
        self._current_encoded = encoded
        self._current_obs_scores = obs_scores

    def _active_preference_tensor(self) -> torch.Tensor | None:
        """Return stacked L2-normalized embeddings from committed bank C + current stars."""
        embs: list[torch.Tensor] = list(self._preference_embs)
        if self._current_encoded is not None and self.starred_indices:
            cur_z = self._current_encoded.embeddings.detach().float().cpu()
            for idx in sorted(self.starred_indices):
                if 0 <= idx < len(self.population):
                    gid = self.population[idx].genome_id
                    if gid not in self._preference_genome_ids:
                        embs.append(F.normalize(cur_z[idx], p=2, dim=-1))
        if not embs:
            return None
        return torch.stack(embs, dim=0)

    def current_breakdown(self) -> HybridScoreBreakdown:
        """Compute live epistemic/pragmatic/hybrid scores for the current generation."""
        self.ensure_initialized()
        assert self._current_encoded is not None
        assert self._current_obs_scores is not None
        return compute_hybrid_scores(
            bald_raw=self._current_obs_scores.score,
            embeddings=self._current_encoded.embeddings,
            preference_embeddings=self._active_preference_tensor(),
            lambda_prag=self.lambda_prag,
            agg=self.pragmatic_agg,
        )

    def toggle_star(self, index: int) -> bool:
        """Toggle pragmatic preference star on candidate ``index`` in the current generation."""
        self.ensure_initialized()
        if index < 0 or index >= len(self.population):
            raise IndexError(f"Candidate index {index} out of range [0, {len(self.population) - 1}].")
        if index in self.starred_indices:
            self.starred_indices.remove(index)
            return False
        self.starred_indices.add(index)
        return True

    def set_lambda_prag(self, value: float) -> float:
        """Set live pragmatic weight ``lambda_prag in [0, 3]``."""
        self.lambda_prag = _validate_finite_lambda(value)
        return self.lambda_prag

    def clear_preferences(self) -> None:
        """Clear all accumulated pragmatic preferences ``C`` and current stars."""
        self._preference_embs.clear()
        self._preference_genome_ids.clear()
        self.starred_indices.clear()

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset session to Generation 0, reusing the already-loaded encoder."""
        self.ensure_initialized()
        new_seed = self.seed if seed is None else int(seed)
        self._reset_evolution_state(seed=new_seed)
        return self.get_state_summary()

    def step(
        self,
        starred_indices: Sequence[int] | None = None,
        lambda_prag: float | None = None,
    ) -> dict[str, Any]:
        """Advance one Hybrid Active Inference evolutionary generation.

        1. Commits starred candidates into the pragmatic preference prior ``C``.
        2. Evaluates ``Score(o_i) = tilde_I_t(o_i; theta) + lambda_prag * tilde_u_C(o_i)``.
        3. Selects parents via scale-invariant Boltzmann Gumbel-top-M.
        4. Updates exact ``RffBlrObserver`` posterior on selected winners.
        5. Reproduces next generation via NEAT mutation/crossover and evaluates it.
        """
        self.ensure_initialized()
        assert self._current_encoded is not None
        assert self._current_obs_scores is not None
        assert self.observer is not None
        assert self.tracker is not None
        assert self.renderer is not None
        if self.speciator is None:
            self.speciator = Speciator(self.neat_cfg)
            self.speciator.speciate(self.population, self.rng)

        effective_lambda = (
            _validate_finite_lambda(lambda_prag) if lambda_prag is not None else self.lambda_prag
        )
        if starred_indices is not None:
            validated_stars: set[int] = set()
            for raw_i in starred_indices:
                idx = int(raw_i)
                if idx < 0 or idx >= len(self.population):
                    raise IndexError(
                        f"Starred index {idx} out of range [0, {len(self.population) - 1}]."
                    )
                validated_stars.add(idx)
            effective_stars = validated_stars
        else:
            effective_stars = set(self.starred_indices)

        # Build candidate preference additions without mutating state yet (VA-04 atomicity)
        cur_z = self._current_encoded.embeddings.detach().float().cpu()
        new_pref_gids: list[int] = []
        new_pref_embs: list[torch.Tensor] = []
        seen_pref_gids = set(self._preference_genome_ids)
        for idx in sorted(effective_stars):
            gid = self.population[idx].genome_id
            if gid not in seen_pref_gids:
                seen_pref_gids.add(gid)
                new_pref_gids.append(gid)
                new_pref_embs.append(F.normalize(cur_z[idx], p=2, dim=-1))

        all_pref_embs = list(self._preference_embs) + new_pref_embs
        pref_tensor = torch.stack(all_pref_embs, dim=0) if all_pref_embs else None

        # Compute hybrid scores & Boltzmann parent selection
        breakdown = compute_hybrid_scores(
            bald_raw=self._current_obs_scores.score,
            embeddings=self._current_encoded.embeddings,
            preference_embeddings=pref_tensor,
            lambda_prag=effective_lambda,
            agg=self.pragmatic_agg,
        )
        sel = boltzmann_select(
            breakdown.hybrid_score,
            self.selection_cfg,
            generator=self.torch_gen,
        )
        winner_idx = sel.parent_indices

        # Ensure population is speciated before reproduction (VA-07)
        if any(g.species_id < 0 for g in self.population):
            self.speciator.speciate(self.population, self.rng)

        # Reproduce & render/encode next generation BEFORE mutating persistent session state (VA-04)
        next_pop = reproduce_population(
            population=self.population,
            scores=breakdown.hybrid_score.tolist(),
            parent_indices=winner_idx,
            pop_size=self.pop_size,
            neat_cfg=self.neat_cfg,
            cppn_cfg=self.cppn_cfg,
            tracker=self.tracker,
            rng=self.rng,
        )
        next_images = self.renderer.render_batch(next_pop, render_size=self.render_size)
        next_encoded = self._encode(next_images)

        # Commit persistent state atomically now that render/encode succeeded
        self.lambda_prag = effective_lambda
        for gid, emb in zip(new_pref_gids, new_pref_embs):
            self._preference_genome_ids.add(gid)
            self._preference_embs.append(emb)

        def _finite_stat(t: torch.Tensor, fn: str) -> float | None:
            fin = t[torch.isfinite(t)]
            if fin.numel() == 0:
                return None
            val = float(fin.mean().item() if fn == "mean" else fin.max().item())
            return val if math.isfinite(val) else None

        self.history.append(
            {
                "gen": self.generation,
                "bald_mean": _finite_stat(breakdown.bald_raw, "mean"),
                "bald_max": _finite_stat(breakdown.bald_raw, "max"),
                "pragmatic_mean": _finite_stat(breakdown.pragmatic_raw, "mean"),
                "pragmatic_max": _finite_stat(breakdown.pragmatic_raw, "max"),
                "hybrid_mean": _finite_stat(breakdown.hybrid_score, "mean"),
                "hybrid_max": _finite_stat(breakdown.hybrid_score, "max"),
                "lambda_prag": self.lambda_prag,
                "preference_count": len(self._preference_embs),
                "starred_count": len(effective_stars),
                "n_eff": float(sel.n_eff) if math.isfinite(float(sel.n_eff)) else None,
            }
        )

        self.observer.update(self._current_encoded, winner_idx, generation=self.generation)
        next_obs_scores = self.observer.score(next_encoded)

        # Speciate newly produced generation every step (VA-07)
        self.speciator.speciate(next_pop, self.rng)
        self.population = next_pop
        self.generation += 1
        self.starred_indices.clear()
        self._current_images = next_images.detach().cpu()
        self._current_encoded = next_encoded
        self._current_obs_scores = next_obs_scores

        return self.get_state_summary()

    def render_candidate_png(self, index: int, size: int | None = None) -> bytes:
        """Render a single candidate from the current generation to PNG bytes."""
        self.ensure_initialized()
        if index < 0 or index >= len(self.population):
            raise IndexError(f"Candidate index {index} out of range [0, {len(self.population) - 1}].")
        if size is None or int(size) == self.render_size:
            assert self._current_images is not None
            return tensor_to_png_bytes(self._current_images[index])
        assert self.renderer is not None
        img = self.renderer.render_batch([self.population[index]], render_size=int(size))[0]
        return tensor_to_png_bytes(img)

    def get_state_summary(self) -> dict[str, Any]:
        """Return JSON-serializable state for the current generation."""
        self.ensure_initialized()
        assert self._current_obs_scores is not None
        assert self.observer is not None
        breakdown = self.current_breakdown()
        epi = self._current_obs_scores.epistemic.detach().float().cpu()
        alea = self._current_obs_scores.aleatoric.detach().float().cpu()

        def _clean_f(v: float) -> float | None:
            return v if math.isfinite(v) else None

        def _clean_stat(t: torch.Tensor, fn: str) -> float | None:
            fin = t[torch.isfinite(t)]
            if fin.numel() == 0:
                return None
            val = float(fin.mean().item() if fn == "mean" else fin.max().item())
            return val if math.isfinite(val) else None

        candidates: list[dict[str, Any]] = []
        for idx, genome in enumerate(self.population):
            candidates.append(
                {
                    "index": idx,
                    "genome_id": int(genome.genome_id),
                    "num_nodes": len(genome.nodes),
                    "num_conns": len(genome.enabled_connections()),
                    "bald": _clean_f(float(breakdown.bald_raw[idx].item())),
                    "bald_z": _clean_f(float(breakdown.bald_z[idx].item())),
                    "epistemic": _clean_f(float(epi[idx].item())),
                    "aleatoric": _clean_f(float(alea[idx].item())),
                    "pragmatic": _clean_f(float(breakdown.pragmatic_raw[idx].item())),
                    "pragmatic_z": _clean_f(float(breakdown.pragmatic_z[idx].item())),
                    "hybrid_score": _clean_f(float(breakdown.hybrid_score[idx].item())),
                    "starred": idx in self.starred_indices,
                }
            )

        active_prefs = self._active_preference_tensor()
        active_pref_count = int(active_prefs.shape[0]) if active_prefs is not None else 0

        return {
            "generation": self.generation,
            "pop_size": self.pop_size,
            "lambda_prag": self.lambda_prag,
            "pragmatic_agg": self.pragmatic_agg,
            "encoder_backend": self.encoder_backend,
            "device": str(self.device),
            "preference_count": len(self._preference_embs),
            "active_preference_count": active_pref_count,
            "starred_indices": sorted(self.starred_indices),
            "observer_updates": int(self.observer.num_updates),
            "stats": {
                "bald_mean": _clean_stat(breakdown.bald_raw, "mean"),
                "bald_max": _clean_stat(breakdown.bald_raw, "max"),
                "epistemic_mean": _clean_stat(epi, "mean"),
                "aleatoric_mean": _clean_stat(alea, "mean"),
                "pragmatic_mean": _clean_stat(breakdown.pragmatic_raw, "mean"),
                "pragmatic_max": _clean_stat(breakdown.pragmatic_raw, "max"),
                "hybrid_mean": _clean_stat(breakdown.hybrid_score, "mean"),
                "hybrid_max": _clean_stat(breakdown.hybrid_score, "max"),
            },
            "candidates": candidates,
            "history": list(self.history[-50:]),
        }

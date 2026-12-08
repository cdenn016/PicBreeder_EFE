"""Unit and integration tests for MultiBackboneEncoder and Phase 5 configs."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from efe_picbreeder.config import load_config
from efe_picbreeder.encoder import BaseEncoder, MultiBackboneEncoder
from efe_picbreeder.engine.runner import build_encoder
from efe_picbreeder.observer import RffBlrObserver

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyEncoder(BaseEncoder):
    """Lightweight deterministic encoder for fast algebraic unit tests."""

    def __init__(self, dim: int, seed: int = 0) -> None:
        self.dim = dim
        self.device = torch.device("cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self._proj = torch.randn((3 * 8 * 8, dim), generator=gen, dtype=torch.float32)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(images.float(), (8, 8)).flatten(1)
        feat = pooled @ self._proj
        return F.normalize(feat, p=2, dim=-1, eps=1e-12)


def test_multi_backbone_unit_norm_and_equal_weighting() -> None:
    dino_dummy = _DummyEncoder(dim=384, seed=1)
    clip_dummy = _DummyEncoder(dim=512, seed=2)
    enc = MultiBackboneEncoder(dinov2_encoder=dino_dummy, clip_encoder=clip_dummy)

    assert enc.dim == 896
    assert enc.dino_dim == 384
    assert enc.clip_dim == 512

    gen = torch.Generator().manual_seed(7)
    imgs = torch.rand((4, 3, 112, 112), generator=gen)
    z = enc.encode(imgs)

    assert z.shape == (4, 896)
    assert z.dtype == torch.float32

    norms = z.norm(p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Equal 1/sqrt(2) norm weighting for each backbone slice
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    dino_norms = z[:, :384].norm(p=2, dim=-1)
    clip_norms = z[:, 384:].norm(p=2, dim=-1)
    assert torch.allclose(dino_norms, torch.full_like(dino_norms, inv_sqrt2), atol=1e-5)
    assert torch.allclose(clip_norms, torch.full_like(clip_norms, inv_sqrt2), atol=1e-5)


def test_multi_backbone_jitter_variance_identity() -> None:
    dino_dummy = _DummyEncoder(dim=384, seed=11)
    clip_dummy = _DummyEncoder(dim=512, seed=22)
    enc = MultiBackboneEncoder(dinov2_encoder=dino_dummy, clip_encoder=clip_dummy)

    gen = torch.Generator().manual_seed(99)
    imgs = torch.rand((5, 3, 64, 64), generator=gen)

    batch = enc.encode_with_jitter(imgs, num_views=3, max_shift_px=1.0)
    assert batch.embeddings.shape == (5, 896)
    assert batch.jitter_var is not None
    assert batch.jitter_var.shape == (5,)
    assert batch.view_embeddings is not None
    assert batch.view_embeddings.shape == (5, 3, 896)

    # Every view embedding lies on S^{895}
    view_norms = batch.view_embeddings.norm(p=2, dim=-1)
    assert torch.allclose(view_norms, torch.ones_like(view_norms), atol=1e-5)

    # Exact identity: jitter_var(S^{895}) == 0.5 * jitter_var_dino + 0.5 * jitter_var_clip
    dino_batch = dino_dummy.encode_with_jitter(imgs, num_views=3, max_shift_px=1.0)
    clip_batch = clip_dummy.encode_with_jitter(imgs, num_views=3, max_shift_px=1.0)
    assert dino_batch.jitter_var is not None and clip_batch.jitter_var is not None
    expected_var = 0.5 * dino_batch.jitter_var + 0.5 * clip_batch.jitter_var
    assert torch.allclose(batch.jitter_var, expected_var, atol=1e-5)

    # Single-view mode disables jitter_var and view_embeddings
    single = enc.encode_with_jitter(imgs, num_views=1, max_shift_px=0.0)
    assert single.embeddings.shape == (5, 896)
    assert single.jitter_var is None
    assert single.view_embeddings is None


def test_phase5_configs_load() -> None:
    cfg_clip = load_config(REPO_ROOT / "configs" / "rff_dinov2_clip.yaml")
    assert cfg_clip.encoder.backend == "dinov2_clip"
    assert cfg_clip.encoder.alpha_jit == 2.0
    assert cfg_clip.cppn.color_mode == "rgb"
    assert cfg_clip.observer.kind == "rff_blr"

    cfg_hsv = load_config(REPO_ROOT / "configs" / "rff_dinov2_hsv.yaml")
    assert cfg_hsv.encoder.backend == "dinov2"
    assert cfg_hsv.encoder.alpha_jit == 2.0
    assert cfg_hsv.cppn.color_mode == "hsv"
    assert cfg_hsv.observer.kind == "rff_blr"


def test_real_dinov2_clip_build_encoder_and_rff_observer() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "rff_dinov2_clip.yaml")
    enc = build_encoder(cfg, torch.device("cpu"))
    assert isinstance(enc, MultiBackboneEncoder)
    assert enc.dim == 896

    # Compare a smooth solid image against high-frequency white noise
    solid = torch.full((1, 3, 112, 112), 0.5, dtype=torch.float32)
    gen = torch.Generator().manual_seed(123)
    noise = torch.rand((1, 3, 112, 112), generator=gen, dtype=torch.float32)
    imgs = torch.cat([solid, noise], dim=0)

    batch = enc.encode_with_jitter(imgs, num_views=2, max_shift_px=1.0)
    assert batch.embeddings.shape == (2, 896)
    assert batch.view_embeddings is not None
    assert batch.view_embeddings.shape == (2, 2, 896)
    assert batch.jitter_var is not None
    assert batch.jitter_var.shape == (2,)
    assert torch.allclose(batch.embeddings.norm(p=2, dim=-1), torch.ones(2), atol=1e-5)

    # White noise must have strictly higher spatial-jitter variance than a flat solid image
    assert float(batch.jitter_var[1].item()) > float(batch.jitter_var[0].item())

    # End-to-end compatibility with RffBlrObserver at d=896
    obs = RffBlrObserver(embed_dim=enc.dim, num_features=256, alpha_jit=2.0, seed=42)
    scores = obs.score(batch)
    assert scores.score.shape == (2,)
    assert torch.isfinite(scores.score).all()
    stats = obs.update(batch, [0], generation=0)
    assert stats["rff_num_updates"] == 1.0
    assert stats["rff_num_observations"] == 1.0
    assert stats["rff_trace_cov"] > 0.0
    scores_after = obs.score(batch)
    assert float(scores_after.score[0].item()) < float(scores.score[0].item())

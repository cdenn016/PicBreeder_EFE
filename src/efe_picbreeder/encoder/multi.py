"""Multi-backbone perceptual encoder concatenating DINOv2 and CLIP on the unit sphere.

Combines L2-normalized embeddings from ``facebook/dinov2-small`` (``d = 384``) and
``openai/clip-vit-base-patch32`` (``d = 512``) with equal norm weighting ``1 / sqrt(2)``:

    z = (1 / sqrt(2)) * [z_dino ; z_clip]  in  S^{895}

so ``||z||_2 = 1`` exactly and both visual lenses contribute equally to cosine
similarity, RBF kernel distances, and spatial-jitter spherical variance:

    jitter_var(o) = (1 / V) * sum_v ||z(T_v(o)) - z_bar(o)||_2^2
                  = 0.5 * jitter_var_dino(o) + 0.5 * jitter_var_clip(o).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from efe_picbreeder.encoder.base import BaseEncoder
from efe_picbreeder.encoder.clip_enc import CLIPEncoder
from efe_picbreeder.encoder.dinov2 import DINOv2Encoder


class MultiBackboneEncoder(BaseEncoder):
    """Frozen multi-backbone encoder concatenating L2-normalized DINOv2 and CLIP."""

    def __init__(
        self,
        dinov2_model_name: str = "facebook/dinov2-small",
        clip_model_name: str = "openai/clip-vit-base-patch32",
        device: torch.device | str = "cpu",
        dinov2_pooling: str = "cls",
        use_amp_bf16: bool = True,
        cpu_bf16: bool = True,
        dinov2_encoder: BaseEncoder | None = None,
        clip_encoder: BaseEncoder | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.dinov2_model_name = dinov2_model_name
        self.clip_model_name = clip_model_name
        self.dinov2_pooling = dinov2_pooling
        self.use_amp_bf16 = use_amp_bf16
        self.cpu_bf16 = cpu_bf16

        self.dinov2: BaseEncoder = (
            dinov2_encoder
            if dinov2_encoder is not None
            else DINOv2Encoder(
                model_name=dinov2_model_name,
                device=self.device,
                pooling=dinov2_pooling,
                use_amp_bf16=use_amp_bf16,
                cpu_bf16=cpu_bf16,
            )
        )
        self.clip: BaseEncoder = (
            clip_encoder
            if clip_encoder is not None
            else CLIPEncoder(
                model_name=clip_model_name,
                device=self.device,
                use_amp_bf16=use_amp_bf16,
                cpu_bf16=cpu_bf16,
            )
        )

        self.dino_dim: int = int(self.dinov2.dim)
        self.clip_dim: int = int(self.clip.dim)
        self.dim: int = self.dino_dim + self.clip_dim
        self._inv_sqrt2: float = 1.0 / math.sqrt(2.0)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` RGB images in ``[0, 1]`` to ``(B, 896)`` on ``S^{895}``."""
        z_dino = F.normalize(self.dinov2.encode(images).float(), p=2, dim=-1, eps=1e-12)
        z_clip = F.normalize(self.clip.encode(images).float(), p=2, dim=-1, eps=1e-12)
        if z_clip.device != z_dino.device:
            z_clip = z_clip.to(z_dino.device)
        z_cat = torch.cat((z_dino * self._inv_sqrt2, z_clip * self._inv_sqrt2), dim=-1)
        return F.normalize(z_cat, p=2, dim=-1, eps=1e-12)

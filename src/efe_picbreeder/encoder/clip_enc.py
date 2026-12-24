"""Frozen CLIP ViT vision encoder (pluggable alternative visual lens).

Loads ``openai/clip-vit-base-patch32`` (or ``patch16``) via HuggingFace
``CLIPVisionModelWithProjection``, resizes inputs to the model's configured
``image_size`` (typically ``224x224``), applies CLIP channel normalization,
and returns L2-normalized projected embeddings ``z_i in S^{511}``.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from efe_picbreeder.device import cuda_has_native_bf16
from efe_picbreeder.encoder.base import BaseEncoder

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPEncoder(BaseEncoder):
    """Frozen HuggingFace CLIP vision tower with projection head."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: torch.device | str = "cpu",
        use_amp_bf16: bool = True,
        cpu_bf16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self.use_amp_bf16 = use_amp_bf16
        self.cpu_bf16 = cpu_bf16

        from transformers import CLIPVisionModelWithProjection

        self.model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

        self.dim = int(self.model.config.projection_dim)
        self.image_size = int(getattr(self.model.config, "image_size", 224))

        self._mean = torch.tensor(_CLIP_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_CLIP_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` RGB images in ``[0, 1]`` to ``(B, d)`` on ``S^{d-1}``."""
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
            cuda_amp_dtype = (
                torch.bfloat16
                if cuda_has_native_bf16()
                else torch.float16
            )
            amp_ctx = torch.amp.autocast("cuda", dtype=cuda_amp_dtype)
        elif self.device.type == "cpu" and self.cpu_bf16:
            amp_ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16)
        else:
            amp_ctx = nullcontext()
        with amp_ctx:
            outputs = self.model(pixel_values=pixel_values)
            feat = outputs.image_embeds

        return F.normalize(feat.float(), p=2, dim=-1, eps=1e-12)

"""Frozen DINOv2 ViT-S/14 perceptual encoder (primary visual lens).

Maps RGB images ``o_i in [0, 1]^{3 x H x W}`` to L2-normalized embeddings
``z_i = phi(o_i) / ||phi(o_i)||_2 in S^{d-1}`` (``d = 384`` for ``cls`` pooling
with ``facebook/dinov2-small``).

Key properties:
- Uses ``interpolate_pos_encoding=True`` so native ``patch_size=14``-aligned
  resolutions such as ``70x70`` (26 tokens) and ``112x112`` (65 tokens) run
  directly without upsampling to ``224x224``.
- Enables ``torch.amp.autocast("cuda", dtype=torch.bfloat16)`` on BF16-capable
  CUDA devices (falling back to ``torch.float16`` autocast on T4/V100/P100 GPUs
  without native BF16 support) while returning ``float32`` L2-normalized
  embeddings for numerical stability in downstream Bayesian observers.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from efe_picbreeder.device import cuda_has_native_bf16
from efe_picbreeder.encoder.base import BaseEncoder

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv2Encoder(BaseEncoder):
    """Frozen HuggingFace DINOv2 vision encoder."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        device: torch.device | str = "cpu",
        target_size: int | None = None,
        pooling: str = "cls",
        use_amp_bf16: bool = True,
        cpu_bf16: bool = True,
    ) -> None:
        if pooling not in ("cls", "cls_mean", "cls_patch_mean"):
            raise ValueError(
                f"Unsupported pooling={pooling!r}; expected 'cls', 'cls_mean', or 'cls_patch_mean'."
            )

        self.model_name = model_name
        self.device = torch.device(device)
        self.target_size = target_size
        self.pooling = pooling
        self.use_amp_bf16 = use_amp_bf16
        self.cpu_bf16 = cpu_bf16

        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

        self.patch_size = int(getattr(self.model.config, "patch_size", 14))
        hidden_size = int(self.model.config.hidden_size)
        self.dim = hidden_size if pooling == "cls" else 2 * hidden_size

        self._mean = torch.tensor(_IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    def _prepare_pixels(self, images: torch.Tensor) -> torch.Tensor:
        """Resize if needed for patch alignment and apply ImageNet normalization."""
        x = images.to(device=self.device, dtype=torch.float32)
        _, _, h, w = x.shape

        if self.target_size is not None:
            th = tw = int(self.target_size)
        else:
            # Keep native resolution when already divisible by patch_size (e.g. 70, 112, 224)
            th = h if (h % self.patch_size == 0) else max(self.patch_size, round(h / self.patch_size) * self.patch_size)
            tw = w if (w % self.patch_size == 0) else max(self.patch_size, round(w / self.patch_size) * self.patch_size)

        if h != th or w != tw:
            x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False, antialias=True)

        return (x - self._mean) / self._std

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` RGB images in ``[0, 1]`` to ``(B, d)`` on ``S^{d-1}``."""
        pixel_values = self._prepare_pixels(images)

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
            outputs = self.model(pixel_values=pixel_values, interpolate_pos_encoding=True)
            hidden = outputs.last_hidden_state
            cls_tok = hidden[:, 0, :]
            if self.pooling == "cls":
                feat = cls_tok
            else:
                patch_mean = hidden[:, 1:, :].mean(dim=1)
                feat = torch.cat((cls_tok, patch_mean), dim=-1)

        return F.normalize(feat.float(), p=2, dim=-1, eps=1e-12)

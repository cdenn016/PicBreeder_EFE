"""Downsampled raw pixel-space encoder for Baseline A / pixel novelty ablations.

Downsamples ``(B, 3, H, W)`` images in ``[0, 1]`` to ``target_size x target_size``
(default ``32x32``, yielding ``d = 3 * 32 * 32 = 3072``) and flattens.

By default ``normalize=False`` preserves raw pixel intensities so distinct solid
grayscales ``(c, c, c)`` never collapse onto the same unit vector.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from efe_picbreeder.encoder.base import BaseEncoder


class PixelEncoder(BaseEncoder):
    """Raw downsampled pixel-vector encoder."""

    def __init__(
        self,
        target_size: int = 32,
        device: torch.device | str = "cpu",
        normalize: bool = False,
    ) -> None:
        self.target_size = int(target_size)
        self.device = torch.device(device)
        self.normalize = bool(normalize)
        self.dim = 3 * self.target_size * self.target_size

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` RGB images in ``[0, 1]`` to ``(B, 3 * S * S)``."""
        x = images.to(device=self.device, dtype=torch.float32)
        _, _, h, w = x.shape
        if h != self.target_size or w != self.target_size:
            x = F.interpolate(
                x,
                size=(self.target_size, self.target_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        flat = x.reshape(x.shape[0], -1)
        if self.normalize:
            return F.normalize(flat, p=2, dim=-1, eps=1e-12)
        return flat

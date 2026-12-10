"""Abstract perceptual encoder interface and spatial-jitter aleatoric variance.

All perceptual encoders map rendered CPPN images ``o_i in [0, 1]^{3 x H x W}``
to L2-normalized embeddings ``z_i = phi(o_i) / ||phi(o_i)||_2 in S^{d-1}``.

When spatial jitter is enabled (``num_views >= 1`` and ``max_shift_px > 0``),
``encode_with_jitter`` evaluates ``V`` views (``V = 2`` for ``num_views == 1``:
unperturbed base + 1 shifted view; ``V = num_views`` total views including the
unperturbed base for ``num_views >= 2``; ``num_views <= 0`` or ``max_shift_px <= 0``
disables jitter) via sub-pixel bilinear resampling (``F.grid_sample`` with
reflection padding) and computes the empirical perturbation variance on the unit sphere:

    jitter_var(o_i) = (1 / V) * sum_{v=1}^{V} ||z(T_v(o_i)) - z_bar(o_i)||_2^2
                    = 1 - ||z_bar(o_i)||_2^2  in [0, 1],

where ``z_bar(o_i) = (1 / V) * sum_{v=1}^{V} z(T_v(o_i))``.

High-frequency aliasing / chaotic CPPNs suffer large embedding shifts under
sub-pixel jitter, producing large ``jitter_var(o_i)`` and inflating the
observer's aleatoric variance ``sigma^2_alea(o_i) = sigma^2_0 + alpha_jit * jitter_var(o_i)``,
which suppresses their BALD score on first sight.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass
class EncodedBatch:
    """Container for L2-normalized perceptual embeddings and optional jitter views.

    Attributes:
        embeddings: ``(B, d)`` float32 L2-normalized embeddings on ``S^{d-1}``.
        jitter_var: Optional ``(B,)`` float32 empirical perturbation variance in ``[0, 1]``
            computed as ``(1/V) * sum_v ||z(T_v(o_i)) - z_bar(o_i)||_2^2``.
        view_embeddings: Optional ``(B, V, d)`` float32 L2-normalized embeddings of the
            ``V`` jittered views (index 0 is always the unperturbed image).
    """

    embeddings: torch.Tensor
    jitter_var: torch.Tensor | None = None
    view_embeddings: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    def select(self, indices: list[int] | torch.Tensor) -> "EncodedBatch":
        """Slice the batch along the batch dimension by ``indices`` (int list/tensor or bool mask)."""
        if isinstance(indices, list):
            idx = torch.tensor(indices, dtype=torch.long, device=self.embeddings.device)
        elif isinstance(indices, torch.Tensor) and indices.dtype == torch.bool:
            # H5: Convert 1D boolean masks via nonzero instead of casting bool->long (0/1 indices).
            if indices.ndim != 1 or int(indices.shape[0]) != len(self):
                raise ValueError(
                    f"Boolean mask must have shape ({len(self)},), got {tuple(indices.shape)}."
                )
            idx = torch.nonzero(indices, as_tuple=False).reshape(-1).to(device=self.embeddings.device)
        else:
            idx = indices.to(dtype=torch.long, device=self.embeddings.device)
        return EncodedBatch(
            embeddings=self.embeddings.index_select(0, idx),
            jitter_var=(
                self.jitter_var.index_select(0, idx)
                if self.jitter_var is not None
                else None
            ),
            view_embeddings=(
                self.view_embeddings.index_select(0, idx)
                if self.view_embeddings is not None
                else None
            ),
        )

    def to(self, device: torch.device | str) -> "EncodedBatch":
        """Move all present tensors to ``device``."""
        return EncodedBatch(
            embeddings=self.embeddings.to(device),
            jitter_var=self.jitter_var.to(device) if self.jitter_var is not None else None,
            view_embeddings=(
                self.view_embeddings.to(device)
                if self.view_embeddings is not None
                else None
            ),
        )


@lru_cache(maxsize=64)
def _get_subpixel_shift_grid(
    h: int,
    w: int,
    dx_px: float,
    dy_px: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build and cache a ``(1, H, W, 2)`` sampling grid for ``_subpixel_shift``."""
    # Create outside inference_mode so the cached grid is safe in both grad & no_grad calls
    with torch.inference_mode(False), torch.no_grad():
        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid_x = grid_x + (2.0 * dx_px / w)
        grid_y = grid_y + (2.0 * dy_px / h)
        return torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).contiguous()


def _subpixel_shift(images: torch.Tensor, dx_px: float, dy_px: float) -> torch.Tensor:
    """Apply a deterministic sub-pixel spatial shift via bilinear ``F.grid_sample``.

    Args:
        images: ``(B, C, H, W)`` float tensor in ``[0, 1]``.
        dx_px: Horizontal shift in pixels.
        dy_px: Vertical shift in pixels.

    Returns:
        Shifted images of shape ``(B, C, H, W)`` clamped to ``[0, 1]``.
    """
    dx = float(dx_px)
    dy = float(dy_px)
    if dx == 0.0 and dy == 0.0:
        return images
    b, _, h, w = images.shape

    # Normalized coordinates in [-1, 1] for align_corners=False:
    # A shift of +dx_px pixels corresponds to +2 * dx_px / W in normalized coords.
    base_grid = _get_subpixel_shift_grid(h, w, dx, dy, images.device, images.dtype)
    grid = base_grid.expand(b, h, w, 2)

    shifted = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )
    return shifted.clamp(0.0, 1.0)


def _jitter_offsets(num_views: int, max_shift_px: float) -> list[tuple[float, float]]:
    """Return deterministic ``(dx_px, dy_px)`` offsets for ``num_views`` views.

    View 0 is always ``(0.0, 0.0)`` (the unperturbed image). View 1 uses a
    diagonal sub-pixel shift ``(0.5 * max_shift_px, 0.5 * max_shift_px)`` which
    maximally exposes Nyquist/high-frequency aliasing while leaving smooth
    structured CPPNs nearly invariant. Additional views cycle through the
    remaining diagonal and cardinal sub-pixel offsets.
    """
    s = 0.5 * float(max_shift_px)
    candidates = [
        (0.0, 0.0),
        (s, s),
        (-s, s),
        (s, -s),
        (-s, -s),
        (max_shift_px, 0.0),
        (0.0, max_shift_px),
        (-max_shift_px, 0.0),
        (0.0, -max_shift_px),
    ]
    if num_views <= len(candidates):
        return candidates[:num_views]
    offsets = list(candidates)
    while len(offsets) < num_views:
        k = len(offsets)
        angle = 2.0 * math.pi * (k / num_views)
        offsets.append((float(s * math.cos(angle)), float(s * math.sin(angle))))
    return offsets


def heldout_jitter_offsets(
    num_views: int,
    max_shift_px: float,
    offset_seed: int,
    *,
    exclude: Sequence[tuple[float, float]] | None = None,
    min_separation_px: float = 0.1,
    max_tries: int = 10_000,
) -> list[tuple[float, float]]:
    r"""Deterministic sub-pixel offsets disjoint from the offsets used for selection.

    Offsets are drawn uniformly from $[-m, m]^2$ ($m$ = ``max_shift_px``) with a generator seeded by
    ``offset_seed`` and rejected when closer than ``min_separation_px`` (Euclidean, in pixels) to any
    excluded offset or to an offset already drawn. By default every canonical offset of
    :func:`_jitter_offsets` (including the unperturbed view ``(0, 0)``) is excluded, so the held-out
    views share no view with admission (``(0,0)``, ``(m/2, m/2)``) or with the 5-view stress test.
    """
    if num_views <= 0:
        raise ValueError(f"num_views must be positive, got {num_views}")
    if max_shift_px <= 0.0:
        raise ValueError(f"max_shift_px must be positive, got {max_shift_px}")
    excl = list(exclude) if exclude is not None else _jitter_offsets(9, max_shift_px)
    gen = torch.Generator().manual_seed(int(offset_seed))
    out: list[tuple[float, float]] = []
    tries = 0
    while len(out) < num_views:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("Could not place held-out offsets; lower min_separation_px or num_views")
        dx, dy = ((torch.rand(2, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * float(max_shift_px)).tolist()
        if all(math.hypot(dx - ex, dy - ey) >= min_separation_px for ex, ey in excl + out):
            out.append((float(dx), float(dy)))
    return out


@torch.no_grad()
def encode_views_at_offsets(
    encoder: "BaseEncoder",
    images: torch.Tensor,
    offsets: Sequence[tuple[float, float]],
) -> EncodedBatch:
    """Encode ``images`` at explicit sub-pixel ``offsets`` (no implicit unperturbed view).

    Returns ``embeddings`` = the first listed view, ``view_embeddings`` of shape ``(B, V, d)`` and the
    same dispersion ``jitter_var`` as :meth:`BaseEncoder.encode_with_jitter`.
    """
    if len(offsets) == 0:
        raise ValueError("offsets must be non-empty")
    b = images.shape[0]
    views = [_subpixel_shift(images, float(dx), float(dy)) for dx, dy in offsets]
    z_all = encoder.encode(torch.cat(views, dim=0))  # (V * B, d)
    d = z_all.shape[-1]
    view_embeddings = z_all.view(len(offsets), b, d).permute(1, 0, 2).contiguous()  # (B, V, d)
    z_mean = view_embeddings.mean(dim=1, keepdim=True)
    jitter_var = (view_embeddings - z_mean).pow(2).sum(dim=-1).mean(dim=1).clamp(min=0.0)  # (B,)
    return EncodedBatch(
        embeddings=view_embeddings[:, 0, :].contiguous(),
        jitter_var=jitter_var,
        view_embeddings=view_embeddings,
    )


class BaseEncoder(ABC):
    """Abstract base class for frozen perceptual encoders ``phi(o)``."""

    dim: int
    device: torch.device

    @abstractmethod
    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode a batch of RGB images ``(B, 3, H, W)`` in ``[0, 1]``.

        Returns:
            ``(B, d)`` float32 tensor of L2-normalized embeddings on ``S^{d-1}``.
        """

    @torch.no_grad()
    def encode_with_jitter(
        self,
        images: torch.Tensor,
        num_views: int = 2,
        max_shift_px: float = 1.0,
    ) -> EncodedBatch:
        """Encode images and optionally estimate spatial-jitter aleatoric variance.

        ``num_views`` semantics:
        - ``num_views <= 0`` (or ``max_shift_px <= 0``): disables jitter, runs a
          single forward pass, and sets ``jitter_var=None`` and ``view_embeddings=None``.
        - ``num_views == 1`` (with ``max_shift_px > 0``): evaluates base view 0 plus
          1 sub-pixel shifted view (``V = 2`` total views).
        - ``num_views >= 2`` (with ``max_shift_px > 0``): evaluates ``V = num_views``
          total views including the unperturbed base view 0.

        When enabled, all ``V`` views are encoded in a single batched pass and the
        empirical spherical perturbation variance is computed as:

            jitter_var(o_i) = (1 / V) * sum_{v=1}^{V} ||z(T_v(o_i)) - z_bar(o_i)||_2^2.

        Args:
            images: ``(B, 3, H, W)`` float tensor in ``[0, 1]``.
            num_views: Spatial-jitter view count setting (default 2; ``0`` disables,
                ``1`` = base + 1 shifted view [2 total], ``>= 2`` = total views).
            max_shift_px: Maximum shift scale in pixels (default 1.0 -> 0.5 px sub-pixel shift).

        Returns:
            ``EncodedBatch`` with ``embeddings`` of shape ``(B, d)``,
            ``jitter_var`` of shape ``(B,)``, and ``view_embeddings`` of shape ``(B, V, d)``.
        """
        if num_views <= 0 or max_shift_px <= 0.0:
            emb = self.encode(images)
            return EncodedBatch(embeddings=emb, jitter_var=None, view_embeddings=None)

        # num_views=1 with max_shift_px > 0 means base (view 0) + 1 shifted view (2 total views)
        effective_views = 2 if num_views == 1 else int(num_views)

        b = images.shape[0]
        offsets = _jitter_offsets(effective_views, max_shift_px)
        views = [_subpixel_shift(images, dx, dy) for dx, dy in offsets]
        # Stack as (V * B, 3, H, W) -> encode -> reshape to (V, B, d) -> (B, V, d)
        stacked = torch.cat(views, dim=0)
        z_all = self.encode(stacked)
        d = z_all.shape[-1]
        view_embeddings = z_all.view(effective_views, b, d).permute(1, 0, 2).contiguous()

        # Primary embedding is the unperturbed view 0
        embeddings = view_embeddings[:, 0, :].contiguous()

        # Empirical spherical dispersion: (1/V) * sum_v ||z_v - z_bar||_2^2 in [0, 1]
        z_mean = view_embeddings.mean(dim=1, keepdim=True)  # (B, 1, d)
        diff = view_embeddings - z_mean
        jitter_var = diff.pow(2).sum(dim=-1).mean(dim=1).clamp(min=0.0)  # (B,)

        return EncodedBatch(
            embeddings=embeddings,
            jitter_var=jitter_var,
            view_embeddings=view_embeddings,
        )

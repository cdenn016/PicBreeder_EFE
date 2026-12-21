r"""Anti-aliased CPPN rendering by supersampling on a nested coordinate grid.

:class:`~efe_picbreeder.cppn.renderer.CPPNRenderer` evaluates a genome at the $N$ points of
``linspace(-1, 1, N)`` per axis, one point sample per pixel. A CPPN whose output varies faster
than the pixel spacing $h = 2/(N-1)$ is then aliased: the image shows a pattern that depends on
where the samples fall and not on the function alone. The renderer here evaluates the same genome
on the grid of $N_f = k(N-1)+1$ points per axis, which contains the coarse grid as every $k$-th
point, and averages over one coarse pixel.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer


def fine_size(render_size: int, factor: int) -> int:
    r"""Points per axis of the nested fine grid, $N_f = k(N-1)+1$."""
    if render_size < 2:
        raise ValueError(f"render_size must be at least 2, got {render_size}")
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")
    return int(factor) * (int(render_size) - 1) + 1


def box_kernel_1d(factor: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    r"""Trapezoid weights of a box of width one coarse pixel, sampled on the fine grid.

    For even $k$ the box $[-h/2, h/2]$ around a coarse point covers the fine offsets
    $-k/2, \dots, k/2$, and the trapezoid rule gives
    $$ w = \tfrac{1}{k}\big(\tfrac12, 1, \dots, 1, \tfrac12\big), \qquad \textstyle\sum_j w_j = 1, $$
    of length $k+1$. For $k = 2$ this is $(\tfrac14, \tfrac12, \tfrac14)$. Returns shape ``(k + 1,)``.
    """
    if factor < 2 or factor % 2 != 0:
        raise ValueError(f"factor must be a positive even integer, got {factor}")
    w = torch.ones(factor + 1, dtype=dtype)
    w[0] = 0.5
    w[-1] = 0.5
    return w / float(factor)


def box_downsample(fine: torch.Tensor, factor: int) -> torch.Tensor:
    r"""Average a fine render over one coarse pixel around every coarse grid point.

    Args:
        fine: ``(B, C, N_f, N_f)`` render on the nested fine grid, $N_f = k(N-1)+1$.
        factor: Even supersampling factor $k$ per axis.

    Returns:
        ``(B, C, N, N)`` image whose pixel $(i, j)$ is the separable box average of ``fine``
        centered on fine index $(ki, kj)$. A function that is linear across the box is returned
        unchanged at the interior coarse grid points. Half of a border pixel's box lies outside
        the rendered domain; the samples there are replaced by the border value, which moves the
        effective center of a border pixel inward by $h/8$.
    """
    if fine.dim() != 4 or fine.shape[-1] != fine.shape[-2]:
        raise ValueError(f"expected a square (B, C, N_f, N_f) tensor, got {tuple(fine.shape)}")
    n_fine = int(fine.shape[-1])
    if (n_fine - 1) % factor != 0:
        raise ValueError(f"fine size {n_fine} is not of the form k(N-1)+1 with k={factor}")
    channels = int(fine.shape[1])
    half = factor // 2
    w = box_kernel_1d(factor, dtype=fine.dtype).to(fine.device)  # (k+1,)
    padded = F.pad(fine, (half, half, half, half), mode="replicate")  # (B, C, N_f + k, N_f + k)
    kernel_x = w.view(1, 1, 1, -1).expand(channels, 1, 1, -1)  # (C, 1, 1, k+1)
    kernel_y = w.view(1, 1, -1, 1).expand(channels, 1, -1, 1)  # (C, 1, k+1, 1)
    out = F.conv2d(padded, kernel_x, stride=(1, factor), groups=channels)  # (B, C, N_f + k, N)
    out = F.conv2d(out, kernel_y, stride=(factor, 1), groups=channels)  # (B, C, N, N)
    return out


class SupersampledRenderer:
    r"""Renders genomes at $k$ times the linear resolution and box-averages to the target size.

    With $f$ the genome's color function and $x_i$ the coarse grid points, pixel $i$ of the
    standard renderer is the point sample $f(x_i)$, and pixel $i$ here is
    $$ \bar f(x_i) = \sum_{a,b} w_a w_b\, f\big(x_i + (a h/k,\ b h/k)\big), $$
    with $w$ the weights of :func:`box_kernel_1d`. The average is taken on the RGB output, after
    the renderer's color mapping. ``factor = 1`` returns the standard render.

    Attributes the wrapper does not define are looked up on ``inner``, so it can replace the
    ``renderer`` attribute of an :class:`~efe_picbreeder.engine.runner.EvolutionRunner`.
    """

    def __init__(self, inner: CPPNRenderer, factor: int = 2, chunk_size: int = 48) -> None:
        if factor != 1 and (factor < 2 or factor % 2 != 0):
            raise ValueError(f"factor must be 1 or a positive even integer, got {factor}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.inner = inner
        self.factor = int(factor)
        self.chunk_size = int(chunk_size)

    def __getattr__(self, name: str) -> Any:
        if name in ("inner", "factor", "chunk_size"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def render_batch(self, genomes: list[Genome], render_size: int | None = None) -> torch.Tensor:
        """Render ``genomes`` into anti-aliased RGB images of shape ``(B, 3, N, N)`` in ``[0, 1]``."""
        size = int(self.inner.cfg.render_size if render_size is None else render_size)
        if self.factor == 1:
            return self.inner.render_batch(genomes, render_size=size)
        n_fine = fine_size(size, self.factor)
        out: list[torch.Tensor] = []
        for start in range(0, len(genomes), self.chunk_size):
            fine = self.inner.render_batch(genomes[start : start + self.chunk_size], render_size=n_fine)  # (b, 3, N_f, N_f)
            out.append(box_downsample(fine, self.factor).clamp(0.0, 1.0))
        if not out:
            raise ValueError("genomes list must be non-empty.")
        return torch.cat(out, dim=0)

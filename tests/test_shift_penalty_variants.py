"""Helpers of scripts/measure_shift_penalty_variants.py (12-pixel images, pixel encoder, no model)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.encoder.base import _subpixel_shift


def _load(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


var = _load("measure_shift_penalty_variants")


def _images(n: int = 3, size: int = 12, seed: int = 0) -> torch.Tensor:
    return torch.rand(n, 3, size, size, generator=torch.Generator().manual_seed(seed))


def test_integer_shift_is_a_translation_without_interpolation() -> None:
    img = _images()
    shifted = var.integer_shift(img, 1, 1)
    # out[y, x] = in[y + 1, x + 1] away from the far border: no pixel value is mixed with a neighbor.
    assert torch.allclose(shifted[..., :-1, :-1], img[..., 1:, 1:], atol=1e-5)
    assert torch.allclose(var.integer_shift(img, 1, 0)[..., :, :-1], img[..., :, 1:], atol=1e-5)
    # The implemented half-pixel view does mix neighbors: it is the 2 x 2 box average.
    half = _subpixel_shift(img, 0.5, 0.5)
    box = 0.25 * (img[..., :-1, :-1] + img[..., 1:, :-1] + img[..., :-1, 1:] + img[..., 1:, 1:])
    assert torch.allclose(half[..., :-1, :-1], box, atol=1e-5)


def test_binomial_blur_is_the_box_blur_applied_forward_and_backward() -> None:
    img = _images(seed=1).double()
    blurred = var.binomial_blur(img)
    assert blurred.shape == img.shape
    box = 0.25 * (img[..., :-1, :-1] + img[..., 1:, :-1] + img[..., :-1, 1:] + img[..., 1:, 1:])  # (.., 11, 11)
    twice = 0.25 * (box[..., :-1, :-1] + box[..., 1:, :-1] + box[..., :-1, 1:] + box[..., 1:, 1:])  # (.., 10, 10)
    assert torch.allclose(blurred[..., 1:-1, 1:-1], twice, atol=1e-12)
    const = torch.full((1, 3, 12, 12), 0.4, dtype=torch.float64)
    assert torch.allclose(var.binomial_blur(const), const, atol=1e-12)
    # A Nyquist checkerboard is removed entirely, by the blur and by the half-pixel view alike.
    yy, xx = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    checker = (((xx + yy) % 2).double()).expand(1, 3, 12, 12).clone()
    assert float((var.binomial_blur(checker)[..., 1:-1, 1:-1] - 0.5).abs().max()) < 1e-12
    assert float((_subpixel_shift(checker.float(), 0.5, 0.5)[..., 1:-1, 1:-1] - 0.5).abs().max()) < 1e-5
    # The integer translation leaves it a checkerboard.
    assert float(var.integer_shift(checker.float(), 1, 0)[..., 1:-1, 1:-1].std()) > 0.4


def test_two_view_variance_is_the_runner_shift_variance() -> None:
    enc = PixelEncoder(target_size=12, normalize=True)
    img = _images(n=5, seed=2)
    batch = enc.encode_with_jitter(img, num_views=2, max_shift_px=1.0)
    manual = var.two_view_variance(enc.encode(img), enc.encode(_subpixel_shift(img, 0.5, 0.5)))
    assert torch.allclose(batch.jitter_var.double(), manual, atol=1e-7)
    # max_shift_px = 2 turns the second view into the integer diagonal translation.
    batch_int = enc.encode_with_jitter(img, num_views=2, max_shift_px=2.0)
    manual_int = var.two_view_variance(enc.encode(img), enc.encode(var.integer_shift(img, 1, 1)))
    assert torch.allclose(batch_int.jitter_var.double(), manual_int, atol=1e-7)


def test_relative_energy_and_rank_statistics() -> None:
    img = _images(seed=3)
    assert torch.allclose(var.relative_energy(img, img), torch.zeros(3, dtype=torch.float64))
    flat = torch.full((1, 3, 12, 12), 0.5)
    assert float(var.relative_energy(flat, flat + 1e-3)) == pytest.approx(1.0, rel=1e-3)  # variance floor of 1e-6

    assert var.partial_corr(0.5, 0.0, 0.0) == pytest.approx(0.5)
    assert var.partial_corr(0.72, 0.9, 0.8) == pytest.approx(0.0, abs=1e-12)
    g = torch.Generator().manual_seed(4)
    x1 = torch.exp(torch.randn(400, generator=g, dtype=torch.float64))
    x2 = torch.exp(torch.randn(400, generator=g, dtype=torch.float64))
    fit = var.loglog_fit(3.0 * x1.pow(0.7) * x2.pow(0.2), x1, x2)
    assert fit["b_first"] == pytest.approx(0.7, abs=1e-9) and fit["b_second"] == pytest.approx(0.2, abs=1e-9)
    assert fit["intercept"] == pytest.approx(math.log(3.0), abs=1e-9) and fit["r2_both"] == pytest.approx(1.0, abs=1e-12)
    assert fit["r2_first_only"] > fit["r2_second_only"]
    assert var.spearman(x1, x1.pow(3.0)) == pytest.approx(1.0)

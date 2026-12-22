"""The twin trainer stops early only when the absolute and the relative fit are both good enough."""

from __future__ import annotations

import pytest
import torch

from efe_picbreeder.diagnostics.layerize import EARLY_STOP_R2, early_stop_mse_threshold


def _picture(sd: float) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, 64).expand(3, 64, 64)
    return 0.5 + sd * x / x.std(unbiased=False)


def test_high_contrast_picture_keeps_the_absolute_bar() -> None:
    assert early_stop_mse_threshold(_picture(0.25), 42.0, 6e-5) == pytest.approx(10.0**-4.2)


@pytest.mark.parametrize("sd", [0.014, 0.05, 0.08])
def test_low_contrast_picture_waits_for_the_relative_bar(sd: float) -> None:
    threshold = early_stop_mse_threshold(_picture(sd), 42.0, 6e-5)
    assert threshold < 10.0**-4.2
    assert 1.0 - threshold / sd**2 == pytest.approx(EARLY_STOP_R2, abs=1e-6)


def test_constant_picture_has_no_relative_bar() -> None:
    assert early_stop_mse_threshold(torch.full((3, 8, 8), 0.5), 42.0, 6e-5) == pytest.approx(10.0**-4.2)

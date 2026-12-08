"""Vectorized PyTorch CPPN activation primitives (ARCHITECTURE.md Section 2.2)."""

from __future__ import annotations

import math
from typing import Callable

import torch


def act_gaussian(x: torch.Tensor) -> torch.Tensor:
    """Gaussian activation: exp(-2.5 * x^2) — bilateral symmetry, localized blobs."""
    return torch.exp(-2.5 * (x * x))


def act_sin(x: torch.Tensor) -> torch.Tensor:
    """Sine activation: sin(pi * x) — periodic repetition, stripes, waves."""
    return torch.sin(math.pi * x)


def act_cos(x: torch.Tensor) -> torch.Tensor:
    """Cosine activation: cos(pi * x) — phase-shifted periodicity, radial rings."""
    return torch.cos(math.pi * x)


def act_tanh(x: torch.Tensor) -> torch.Tensor:
    """Hyperbolic tangent: tanh(x) — smooth signed transitions."""
    return torch.tanh(x)


def act_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Steep NEAT sigmoid: 1 / (1 + exp(-4.9 * x)) — sharp thresholding / edges."""
    return torch.sigmoid(4.9 * x)


def act_abs(x: torch.Tensor) -> torch.Tensor:
    """Absolute value: |x| — reflectional symmetry, sharp creases."""
    return torch.abs(x)


def act_identity(x: torch.Tensor) -> torch.Tensor:
    """Identity: x — linear gradients, pass-through."""
    return x


# Picbreeder-exact zero-centered activation primitives (Kumar et al. 2025 Appendix A.1)
def act_picbreeder_gaussian(x: torch.Tensor) -> torch.Tensor:
    """Zero-centered Picbreeder Gaussian: 2 * exp(-x^2) - 1 in (-1, 1]."""
    return 2.0 * torch.exp(-(x * x)) - 1.0


def act_picbreeder_sin(x: torch.Tensor) -> torch.Tensor:
    """Unscaled Picbreeder sine: sin(x)."""
    return torch.sin(x)


def act_picbreeder_cos(x: torch.Tensor) -> torch.Tensor:
    """Unscaled Picbreeder cosine: cos(x)."""
    return torch.cos(x)


def act_picbreeder_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Zero-centered Picbreeder sigmoid: 2 / (1 + exp(-x)) - 1 in (-1, 1)."""
    return 2.0 * torch.sigmoid(x) - 1.0


ACTIVATION_NAMES: tuple[str, ...] = (
    "gaussian",
    "sin",
    "cos",
    "tanh",
    "sigmoid",
    "abs",
    "identity",
)

ACTIVATION_NAME_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(ACTIVATION_NAMES)
}

ACTIVATION_FNS: tuple[Callable[[torch.Tensor], torch.Tensor], ...] = (
    act_gaussian,
    act_sin,
    act_cos,
    act_tanh,
    act_sigmoid,
    act_abs,
    act_identity,
)

PICBREEDER_ACTIVATION_FNS: tuple[Callable[[torch.Tensor], torch.Tensor], ...] = (
    act_picbreeder_gaussian,
    act_picbreeder_sin,
    act_picbreeder_cos,
    act_tanh,
    act_picbreeder_sigmoid,
    act_abs,
    act_identity,
)

ACTIVATION_PRESETS: dict[str, tuple[Callable[[torch.Tensor], torch.Tensor], ...]] = {
    "default": ACTIVATION_FNS,
    "picbreeder": PICBREEDER_ACTIVATION_FNS,
}

NUM_ACTIVATIONS: int = len(ACTIVATION_FNS)


def get_activation_fns(
    preset: str = "default",
) -> tuple[Callable[[torch.Tensor], torch.Tensor], ...]:
    """Return the activation function tuple for a preset ('default' or 'picbreeder')."""
    if preset not in ACTIVATION_PRESETS:
        raise ValueError(
            f"Unknown activation_preset '{preset}'. Valid options: {tuple(ACTIVATION_PRESETS.keys())}"
        )
    return ACTIVATION_PRESETS[preset]


def get_activation_ids(names: list[str]) -> list[int]:
    """Convert a list of activation names to validated integer IDs."""
    if not names:
        raise ValueError("CPPN activations list must be non-empty.")
    ids: list[int] = []
    for name in names:
        if name not in ACTIVATION_NAME_TO_ID:
            raise ValueError(
                f"Unknown CPPN activation '{name}'. Valid options: {ACTIVATION_NAMES}"
            )
        ids.append(ACTIVATION_NAME_TO_ID[name])
    return ids

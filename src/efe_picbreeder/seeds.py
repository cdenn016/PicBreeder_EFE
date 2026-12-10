"""Named seed presets shared by the multi-seed experiment scripts.

Presets live in ``configs/seeds/presets.yaml`` (a subdirectory, so experiment-config globs skip it). A script keeps its own default seed list and adds a
``--seed-preset NAME`` flag through :func:`add_seed_preset_argument`; :func:`resolve_seeds` then
returns the preset when one is named, and the script's ``--seeds`` value otherwise.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import yaml

SEED_PRESETS_PATH = Path(__file__).resolve().parents[2] / "configs" / "seeds" / "presets.yaml"

# Fallback used only when the YAML file is absent (for example in an installed wheel).
_BUILTIN_PRESETS: dict[str, list[int]] = {
    "dev5": [42, 137, 256, 512, 1024],
    "fresh10": [2027, 3141, 4243, 5501, 6067, 7121, 8191, 9241, 10007, 11003],
    "dev5_plus_fresh5": [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067],
}


def load_seed_presets(path: str | Path | None = None) -> dict[str, list[int]]:
    """Read the named seed lists; duplicate seeds inside one preset raise."""
    p = Path(path) if path is not None else SEED_PRESETS_PATH
    if not p.exists():
        return {k: list(v) for k, v in _BUILTIN_PRESETS.items()}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Seed preset file {p} must be a mapping of name -> list of ints")
    out: dict[str, list[int]] = {}
    for name, vals in raw.items():
        seeds = [int(v) for v in vals]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Seed preset {name!r} contains duplicate seeds: {seeds}")
        out[str(name)] = seeds
    return out


def add_seed_preset_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--seed-preset NAME`` (default: none, so the script's ``--seeds`` default applies)."""
    parser.add_argument(
        "--seed-preset",
        type=str,
        default=None,
        help=f"Named seed list from {SEED_PRESETS_PATH.name} (e.g. fresh10, dev5_plus_fresh5). "
        "Overrides the default --seeds; passing a non-default --seeds as well is an error.",
    )


def resolve_seeds(
    cli_seeds: Sequence[int | str] | None,
    preset: str | None,
    default_seeds: Sequence[int],
    *,
    presets_path: str | Path | None = None,
) -> list[int]:
    """Return the seed list for a run.

    ``cli_seeds`` is the parsed ``--seeds`` value (``None`` if the flag has no default). With a
    preset, an explicitly different ``--seeds`` raises instead of being silently ignored.
    """
    explicit = [int(s) for s in cli_seeds] if cli_seeds is not None else None
    if preset:
        presets = load_seed_presets(presets_path)
        if preset not in presets:
            raise ValueError(f"Unknown seed preset {preset!r}; available: {sorted(presets)}")
        if explicit is not None and explicit != [int(s) for s in default_seeds]:
            raise ValueError("Pass either --seeds or --seed-preset, not both")
        return list(presets[preset])
    return explicit if explicit is not None else [int(s) for s in default_seeds]

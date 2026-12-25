r"""Draw the Phase 3 ``fixed_single_concept`` targets for the seeds of the 10-seed preset that lack one.

Rule (stage 2 cross-paper decision, ``docs/stage2-decisions_2026-12-09.md``): the new targets are drawn
uniformly without replacement from the positions $\{0, \dots, N-1\}$ of the curated concept bank that no
existing target uses, with ``numpy.random.default_rng(20261209)``, one per new seed in increasing seed
order. $N$ is the number of positive (SAE) concepts in the Phase 0 bank, ``len(concept_bank["pos_sae_indices"])``.

The preset records each target as the SAE feature id at the drawn position, and
``run_phase3_sae_eot_ablation.py`` looks that id up in whatever bank it loads. The registered draw was made on
the bank of 2026-12-06. Its positions depend only on $N$, the five earlier positions and the seed list, but the
bank was rebuilt on 2026-12-09 in another order and no copy of the first is kept, so that the same positions
name other features today. ``REGISTERED_POSITIONS`` therefore holds the
position and the feature of every registered target, as the preset listed them while the first bank was in use.

``--check`` repeats the registered draw over positions and compares it and the preset with that record; it exits
non-zero on a difference and needs no artifact. Without it the script draws from the bank it is given, for a new preset.

Usage::

    python llm_efe_picbreeder/scripts/draw_phase3_targets.py
    python llm_efe_picbreeder/scripts/draw_phase3_targets.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "llm_efe_picbreeder" / "configs" / "phase3_sae_eot_ablation_10seed.yaml"
DRAW_RNG_SEED = 20261209
# Bank of 2026-12-06: its size, and per seed the position and the SAE feature id of the target. The first five were
# chosen by hand, the others drawn.
REGISTERED_BANK_SIZE = 256
REGISTERED_POSITIONS: dict[int, tuple[int, int]] = {
    42: (7, 731),
    137: (54, 3394),
    256: (170, 1455),
    512: (29, 1489),
    1024: (110, 10231),
    2048: (33, 2306),
    3141: (191, 6730),
    4096: (4, 1152),
    5555: (68, 10939),
    7777: (190, 2225),
}


def existing_targets(cfg: Mapping[str, Any]) -> dict[int, int]:
    """``seed -> SAE feature id`` already in ``fixed_single_concept_target_sae_ids`` (keys may be str or int)."""
    raw = cfg.get("fixed_single_concept_target_sae_ids") or {}
    return {int(k): int(v) for k, v in raw.items()}


def ids_to_positions(bank: Mapping[str, Any], ids: Mapping[int, int]) -> dict[int, int]:
    """``seed -> bank position`` for ``seed -> SAE feature id`` in the given bank's order."""
    order = [int(x) for x in bank["pos_sae_indices"]]
    missing = {s: f for s, f in ids.items() if f not in order}
    if missing:
        raise SystemExit(f"target SAE features not in this bank: {missing}")
    return {s: order.index(f) for s, f in ids.items()}


def draw_targets(
    num_concepts: int,
    used: Mapping[int, int],
    new_seeds: Sequence[int],
    *,
    rng_seed: int = DRAW_RNG_SEED,
) -> dict[int, int]:
    """Draw one unused concept index per seed in ``new_seeds`` (sorted), uniformly without replacement."""
    seeds = sorted(int(s) for s in new_seeds)
    used_idx = {int(v) for v in used.values()}
    bad = sorted(i for i in used_idx if not 0 <= i < num_concepts)
    if bad:
        raise ValueError(f"existing targets {bad} are outside the bank range [0, {num_concepts})")
    available = np.array(sorted(set(range(int(num_concepts))) - used_idx), dtype=np.int64)
    if available.size < len(seeds):
        raise ValueError(f"only {available.size} unused concepts for {len(seeds)} seeds")
    rng = np.random.default_rng(int(rng_seed))
    picks = rng.choice(available, size=len(seeds), replace=False)
    return {s: int(i) for s, i in zip(seeds, picks)}


def check_registered_draw(targets: Mapping[int, int], original_seeds: Sequence[int], *, rng_seed: int = DRAW_RNG_SEED) -> list[str]:
    """Differences between the registered draw, repeated over positions, and the targets of a preset; empty if none."""
    used = {s: REGISTERED_POSITIONS[s][0] for s in original_seeds}
    new = [s for s in REGISTERED_POSITIONS if s not in used]
    out = []
    for s, pos in draw_targets(REGISTERED_BANK_SIZE, used, new, rng_seed=rng_seed).items():
        if pos != REGISTERED_POSITIONS[s][0]:
            out.append(f"seed {s}: the draw gives position {pos}, recorded is {REGISTERED_POSITIONS[s][0]}")
    for s, (pos, fid) in REGISTERED_POSITIONS.items():
        if targets.get(s) != fid:
            out.append(f"seed {s}: the preset has feature {targets.get(s)}, position {pos} of the first bank held {fid}")
    return out


def load_bank(pt_path: Path) -> dict[str, Any]:
    """Read the concept bank of the Phase 0 artifact (tensors, lists and dicts; no model)."""
    import torch

    try:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    except Exception:  # older artifacts may hold objects the weights-only unpickler rejects
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    return ckpt["concept_bank"]


def concept_label(bank: Mapping[str, Any], idx: int, n_tokens: int = 3) -> str:
    """``c{idx}`` with its SAE feature id and top tokens (the first token is the run script's label tag)."""
    fid = int(bank["pos_sae_indices"][idx])
    toks = list(bank["pos_top_tokens"][idx]) if idx < len(bank["pos_top_tokens"]) else []
    tok_s = " / ".join(str(t).strip() for t in toks[:n_tokens]) or "(no tokens)"
    return f"idx {idx:3d} (sae {fid}: {tok_s})"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--pt", type=Path, default=None, help="Phase 0 artifact (default: teacher.whitening_and_concepts_pt).")
    p.add_argument("--rng-seed", type=int, default=DRAW_RNG_SEED)
    p.add_argument(
        "--original-seeds",
        type=int,
        nargs="+",
        default=[42, 137, 256, 512, 1024],
        help="Seeds whose targets predate the draw; every other seed of the preset is drawn.",
    )
    p.add_argument("--check", action="store_true", help="Repeat the registered draw over positions; fail if it or the config differs from the record.")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    targets = existing_targets(cfg)
    original_ids = {s: targets[s] for s in args.original_seeds if s in targets}
    missing_orig = [s for s in args.original_seeds if s not in targets]
    if missing_orig:
        raise SystemExit(f"original seeds without a target in {args.config}: {missing_orig}")
    new_seeds = [s for s in seeds if s not in original_ids]

    if args.check:
        differences = check_registered_draw(targets, args.original_seeds, rng_seed=args.rng_seed)
        for line in differences:
            print(f"MISMATCH {line}", file=sys.stderr)
        if not differences:
            print(f"Config matches the registered draw: positions {({s: REGISTERED_POSITIONS[s][0] for s in new_seeds if s in REGISTERED_POSITIONS})}.")
        return int(bool(differences))

    pt_path = args.pt or (REPO_ROOT / cfg["teacher"]["whitening_and_concepts_pt"])
    bank = load_bank(pt_path)
    n = int(len(bank["pos_sae_indices"]))
    original = ids_to_positions(bank, original_ids)
    drawn_pos = draw_targets(n, original, new_seeds, rng_seed=args.rng_seed)
    drawn = {s: int(bank["pos_sae_indices"][i]) for s, i in drawn_pos.items()}

    print(f"Phase 0 artifact: {pt_path}")
    print(f"Concept bank: N = {n} curated SAE concepts; rng = numpy.random.default_rng({args.rng_seed})")
    print("Existing targets:")
    for s, i in original.items():
        print(f"  seed {s:5d} -> {concept_label(bank, i)}")
    print("Drawn targets:")
    for s, i in drawn_pos.items():
        print(f"  seed {s:5d} -> {concept_label(bank, i)}")
    print("YAML (fixed_single_concept_target_sae_ids):")
    for s, i in drawn.items():
        print(f"  {s}: {i}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

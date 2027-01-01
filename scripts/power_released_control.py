r"""Power of the test of the three released Picbreeder networks against graphs of their own parts.

The test is that of ``analyze_picbreeder_positive_control.py``, whose functions are used here: each of three networks is
placed among $M = 60$ graphs by the two-sided Monte Carlo $p$-value of ``empirical_p``, and the three values of one
measure are combined by ``fisher_combined``, $X = -2 \sum_{g=1}^{3} \log p_g$ against $\chi^2_6$. The five primary
measures of one kind of graph form a Holm family, whose first step asks for $p \le 0.05 / 5$.

The model of the alternative is not part of the stored analysis and is chosen here: the graphs of a network have values
$r_k \sim \mathcal N(0, 1)$, the network itself has $v \sim \mathcal N(\delta, 1)$, and the three networks are
independent. The power is the share of trials in which the combined $p$-value is at most the level.

Reads no stored file. Run from the repository root::

    python scripts/power_released_control.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_picbreeder_positive_control import PRIMARY, empirical_p, fisher_combined  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def power(shift: float, trials: int, draws: int, networks: int, seed: int) -> dict[str, float]:
    """Share of trials with a combined p-value at most 0.05, and at most the first Holm step over the primary measures."""
    rng = np.random.default_rng(seed)
    first_step = 0.05 / len(PRIMARY)
    uncorrected = corrected = 0
    for _ in range(trials):
        values = shift + rng.standard_normal(networks)
        graphs = rng.standard_normal((networks, draws))
        combined = fisher_combined([empirical_p(float(v), r, False)["p_two_sided"] for v, r in zip(values, graphs)])
        uncorrected += combined <= 0.05
        corrected += combined <= first_step
    return {"uncorrected_5_percent": uncorrected / trials, "first_holm_step": corrected / trials,
            "standard_error_at_most": math.sqrt(0.25 / trials)}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--trials", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="outputs/paper1/released_control_power")
    args = parser.parse_args()
    settings = {"shift_in_graph_sd": 1.0, "trials": args.trials, "draws": 60, "networks": 3, "seed": args.seed,
                "primary_measures": len(PRIMARY)}
    result = {"settings": settings, "power": power(1.0, args.trials, 60, 3, args.seed)}
    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

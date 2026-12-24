"""Stage 2 experimental controls for Paper 2 (``llm_efe_picbreeder``).

Pure-Python and NumPy helpers shared by the phase scripts. Nothing here loads a model.

1. Twin parity per port (:func:`twin_meets_parity`, :func:`summarize_port_parity`) and the paired
   comparison of a reference arm against every control arm on every metric
   (:func:`build_control_comparison_block`), with a Holm correction inside each block.
2. Forgetting at matched target adaptation (:func:`interference_at_adaptation`,
   :func:`matched_adaptation_comparison`).
3. Arm names and effect contrasts for the Deepity-cure $2^k$ factorial
   (:func:`factorial_arm_name`, :func:`parse_factorial_arm_name`, :func:`factorial_effects`).
4. A blinded human audit: export of shuffled elites with a separate key and rubric
   (:func:`export_blinded_audit`) and an importer that computes per-arm rates and Cohen's kappa
   between two raters (:func:`import_blinded_ratings`). No rating is ever generated here.

Every paired statistic goes through ``efe_picbreeder.stats``.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import random
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from efe_picbreeder.stats import exact_sign_flip_test, holm_adjust, paired_comparison, paired_t_interval

# ---------------------------------------------------------------------------
# 1. Twin parity and paired comparisons against every control arm
# ---------------------------------------------------------------------------

PARITY_R2_MIN = 0.99
PARITY_PSNR_MIN_DB = 38.0


def twin_meets_parity(
    r2: float,
    psnr: float,
    *,
    r2_min: float = PARITY_R2_MIN,
    psnr_min: float = PARITY_PSNR_MIN_DB,
) -> bool:
    r"""True when a twin reaches behavioral parity: $R^2 \ge r2\_min$ and $\mathrm{PSNR} \ge psnr\_min$.

    Both conditions are required (the old gate used OR on means). Non-finite values fail.
    """
    r2_f, psnr_f = float(r2), float(psnr)
    if not (math.isfinite(r2_f) and math.isfinite(psnr_f)):
        return False
    return bool(r2_f >= float(r2_min) and psnr_f >= float(psnr_min))


def port_parity_record(
    twins: Mapping[str, Mapping[str, Any]],
    *,
    r2_key: str = "r2",
    psnr_key: str = "psnr",
    r2_min: float = PARITY_R2_MIN,
    psnr_min: float = PARITY_PSNR_MIN_DB,
    required_twins: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Parity record of one port from its twins' parity dicts.

    ``twins`` maps a twin name to its parity dict. The port passes when every twin in
    ``required_twins`` (all twins when ``None``) meets :func:`twin_meets_parity`.
    """
    names = list(required_twins) if required_twins is not None else list(twins)
    rec: dict[str, Any] = {"twins": {}}
    for name, info in twins.items():
        r2 = float(info.get(r2_key, float("nan")))
        psnr = float(info.get(psnr_key, float("nan")))
        rec["twins"][name] = {
            "r2": r2,
            "psnr": psnr,
            "meets_parity": twin_meets_parity(r2, psnr, r2_min=r2_min, psnr_min=psnr_min),
        }
    missing = [n for n in names if n not in rec["twins"]]
    if missing:
        raise KeyError(f"port has no parity record for required twins {missing}")
    rec["required_twins"] = names
    rec["port_ok"] = bool(all(rec["twins"][n]["meets_parity"] for n in names))
    return rec


def summarize_port_parity(ports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count ports and the ones excluded because a required twin missed parity."""
    n = len(ports)
    n_ok = sum(1 for p in ports if bool(p.get("port_ok", False)))
    per_twin: dict[str, dict[str, Any]] = {}
    for p in ports:
        for name, t in p.get("twins", {}).items():
            d = per_twin.setdefault(name, {"r2": [], "psnr": [], "n_miss": 0})
            d["r2"].append(float(t["r2"]))
            d["psnr"].append(float(t["psnr"]))
            d["n_miss"] += 0 if t["meets_parity"] else 1
    twin_summary = {
        name: {
            "n": len(d["r2"]),
            "n_missing_parity": int(d["n_miss"]),
            "r2_min": float(np.nanmin(d["r2"])) if d["r2"] else float("nan"),
            "r2_mean": float(np.nanmean(d["r2"])) if d["r2"] else float("nan"),
            "psnr_min": float(np.nanmin(d["psnr"])) if d["psnr"] else float("nan"),
            "psnr_mean": float(np.nanmean(d["psnr"])) if d["psnr"] else float("nan"),
        }
        for name, d in per_twin.items()
    }
    return {"num_ports": n, "num_ports_included": n_ok, "num_ports_excluded": n - n_ok, "per_twin": twin_summary}


def finite_mean(values: Sequence[float]) -> float:
    """Mean over finite entries; NaN when there are none."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def paired_vs_control(
    ref_values: Sequence[float],
    ctrl_values: Sequence[float],
    *,
    higher_is_better: bool,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Paired comparison of a reference arm with one control arm on matched seeds.

    Seeds where either value is non-finite (for example a seed whose every port was excluded for
    twin parity) are dropped from both arms and listed. Ratios are of raw means.
    """
    a = np.asarray([float(v) for v in ref_values], dtype=np.float64)
    b = np.asarray([float(v) for v in ctrl_values], dtype=np.float64)
    if a.size != b.size:
        raise ValueError(f"arms are not paired: {a.size} vs {b.size}")
    sd = list(seeds) if seeds is not None else list(range(a.size))
    keep = np.isfinite(a) & np.isfinite(b)
    dropped = [int(s) for s, k in zip(sd, keep) if not k]
    if not bool(keep.any()):
        return {"status": "no_valid_pairs", "n": 0, "seeds_dropped": dropped, "higher_is_better": bool(higher_is_better)}
    cmp = paired_comparison(a[keep], b[keep], higher_is_better=higher_is_better)
    cmp["status"] = "ok"
    cmp["seeds_used"] = [int(s) for s, k in zip(sd, keep) if k]
    cmp["seeds_dropped"] = dropped
    cmp["ratio_a_over_b"] = float(cmp["mean_a"] / cmp["mean_b"]) if abs(cmp["mean_b"]) > 1e-15 else None
    cmp["ratio_b_over_a"] = float(cmp["mean_b"] / cmp["mean_a"]) if abs(cmp["mean_a"]) > 1e-15 else None
    return cmp


def build_control_comparison_block(
    metric_values: Mapping[str, Mapping[str, Sequence[float]]],
    higher_is_better: Mapping[str, bool],
    *,
    reference: str,
    controls: Sequence[str],
    seeds: Sequence[int],
    parity_filtered: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Compare ``reference`` against every control on every metric, with Holm across the block.

    Args:
        metric_values: ``metric -> arm label -> per-seed values`` (NaN where undefined).
        higher_is_better: direction per metric.
        reference: arm label of the reference (EFE) arm.
        controls: control arm labels; a control without values for a metric is skipped.
        seeds: seed order of every value list.
        parity_filtered: per metric, whether ports whose twins missed parity were excluded.
    """
    out: dict[str, Any] = {"reference": reference, "controls": list(controls), "seeds": [int(s) for s in seeds], "metrics": {}}
    pvals: dict[str, float] = {}
    for metric, by_arm in metric_values.items():
        if reference not in by_arm:
            continue
        hib = bool(higher_is_better[metric])
        m_out: dict[str, Any] = {
            "higher_is_better": hib,
            "parity_filtered": bool((parity_filtered or {}).get(metric, False)),
            "vs": {},
        }
        for ctrl in controls:
            if ctrl not in by_arm or ctrl == reference:
                continue
            cmp = paired_vs_control(by_arm[reference], by_arm[ctrl], higher_is_better=hib, seeds=seeds)
            m_out["vs"][ctrl] = cmp
            if cmp["status"] == "ok":
                pvals[f"{metric}||{ctrl}"] = float(cmp["p_two_sided"])
        out["metrics"][metric] = m_out
    adj = holm_adjust(pvals)
    for key, p_adj in adj.items():
        metric, ctrl = key.split("||", 1)
        out["metrics"][metric]["vs"][ctrl]["p_two_sided_holm"] = float(p_adj)
    out["holm_family_size"] = len(pvals)
    return out


def render_control_comparison_markdown(block: Mapping[str, Any], *, title: str, decimals: int = 4) -> list[str]:
    """Markdown table of a :func:`build_control_comparison_block` result (one row per metric and control)."""
    lines = [f"### {title}", ""]
    lines.append(
        f"Reference arm `{block['reference']}`; Holm correction over `{block.get('holm_family_size', 0)}` tests in this table. "
        "Rows marked `parity-filtered` exclude ports whose twin missed parity."
    )
    lines.append("")
    lines.append("| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    d = int(decimals)
    for metric, m in block["metrics"].items():
        tag = f"{metric}{' (parity-filtered)' if m['parity_filtered'] else ''}{' (higher better)' if m['higher_is_better'] else ' (lower better)'}"
        for ctrl, c in m["vs"].items():
            if c.get("status") != "ok":
                lines.append(f"| {tag} | `{ctrl}` | n/a | n/a | n/a | n/a | 0/0 | n/a | n/a | `{c.get('seeds_dropped', [])}` |")
                continue
            lines.append(
                f"| {tag} | `{ctrl}` | `{c['mean_a']:.{d}g}` | `{c['mean_b']:.{d}g}` | `{c['mean_diff']:+.{d}g}` "
                f"| `[{c['ci_low']:+.{d}g}, {c['ci_high']:+.{d}g}]` | `{c['a_wins']}/{c['n']}` "
                f"| `{c['p_two_sided']:.4f}` | `{c.get('p_two_sided_holm', float('nan')):.4f}` | `{c['seeds_dropped']}` |"
            )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# 2. Forgetting at matched target adaptation
# ---------------------------------------------------------------------------


def adaptation_fraction(mse_init: float, mse_final: float) -> float:
    r"""Fraction of the target error removed by an edit, $a = 1 - \mathrm{MSE}_{\text{final}} / \mathrm{MSE}_{\text{init}}$.

    $a = 0$ is no movement and $a = 1$ a complete edit; $a < 0$ means the edit made the target worse.
    """
    return float(1.0 - float(mse_final) / max(float(mse_init), 1e-12))


def pareto_lower_frontier(points: Sequence[Sequence[float]], *, include_origin: bool = True) -> list[tuple[float, float]]:
    r"""Lower-interference frontier of ``(adaptation, interference)`` points.

    A point is kept when no other point has adaptation at least as high and interference strictly
    lower. With ``include_origin`` the unedited model $(0, 0)$ is added, which every edit path starts
    from. The result is sorted by adaptation and its interference is nondecreasing.
    """
    pts = [(float(a), float(i)) for a, i in points if math.isfinite(float(a)) and math.isfinite(float(i))]
    if include_origin:
        pts.append((0.0, 0.0))
    if not pts:
        return []
    pts.sort(key=lambda p: (-p[0], p[1]))
    frontier: list[tuple[float, float]] = []
    best = math.inf
    for a, i in pts:
        # ``<=`` keeps a tie at lower adaptation (e.g. the origin beside a zero-interference point), as the
        # docstring states; interference along the frontier stays nondecreasing.
        if i <= best:
            frontier.append((a, i))
            best = i
    frontier.reverse()
    return frontier


InterpolationRule = Literal["linear", "power"]


def interference_at_adaptation(
    points: Sequence[Sequence[float]],
    level: float,
    *,
    include_origin: bool = True,
    rule: InterpolationRule = "linear",
) -> float:
    r"""Smallest interference an arm reaches at adaptation ``level``, interpolated on its frontier.

    Uses the frontier of :func:`pareto_lower_frontier`. For frontier points
    $(a_j, i_j) \le (a_{j+1}, i_{j+1})$ bracketing the level $a^*$, ``"linear"`` returns
    $i_j + (i_{j+1} - i_j)(a^* - a_j)/(a_{j+1} - a_j)$. Interference grows at least like the square of a small
    adaptation, so this chord overstates it, and the more so the farther the two points lie apart.
    ``"power"`` interpolates $\ln i$ linearly in $\ln a$ and reads a level below the first measured point
    $(a_1, i_1)$ as $i_1 (a^*/a_1)^2$; between two points of which one has no interference it is linear.
    Returns NaN when the arm never reaches $a^*$ (no extrapolation) or, without the origin, when $a^*$
    lies below the smallest frontier adaptation.
    """
    if rule not in ("linear", "power"):
        raise ValueError(f"unknown interpolation rule {rule!r}")
    fr = pareto_lower_frontier(points, include_origin=include_origin)
    lv = float(level)
    if rule == "power":
        measured = [(a, i) for a, i in fr if a > 0.0]
        if not measured or lv <= 0.0 or lv > measured[-1][0] + 1e-12:
            return 0.0 if include_origin and lv == 0.0 else float("nan")
        a1, i1 = measured[0]
        if lv < a1:
            return float(i1 * (lv / a1) ** 2) if include_origin else float("nan")
        for (a0, i0), (a1, i1) in zip(measured[:-1], measured[1:]):
            if a0 <= lv <= a1 and i0 > 0.0 and a1 - a0 > 1e-15:
                return float(i0 * (i1 / i0) ** (math.log(lv / a0) / math.log(a1 / a0)))
        fr = measured
    if not fr or lv > fr[-1][0] + 1e-12 or lv < fr[0][0] - 1e-12:
        return float("nan")
    for (a0, i0), (a1, i1) in zip(fr[:-1], fr[1:]):
        if a0 - 1e-12 <= lv <= a1 + 1e-12:
            if a1 - a0 <= 1e-15:
                return float(min(i0, i1))
            return float(i0 + (i1 - i0) * (lv - a0) / (a1 - a0))
    return float(fr[-1][1]) if abs(lv - fr[-1][0]) <= 1e-12 else float(fr[0][1])


def read_below_first_point(points: Sequence[Sequence[float]], level: float) -> bool:
    """The curve reaches ``level``, but only beyond its first measured point, so that the reading rests on the origin."""
    measured = [a for a, _ in pareto_lower_frontier(points, include_origin=False) if a > 0.0]
    return bool(measured) and 0.0 < float(level) < measured[0]


def max_adaptation(points: Sequence[Sequence[float]]) -> float:
    """Largest finite adaptation in a curve (0.0 for an empty curve, the origin)."""
    vals = [float(a) for a, i in points if math.isfinite(float(a)) and math.isfinite(float(i))]
    return max(vals + [0.0])


CurveSet = Mapping[str, Mapping[int, Sequence[Sequence[Sequence[float]]]]]


def common_adaptation_level(curves: CurveSet, *, fraction: float = 1.0) -> float:
    """``fraction`` times the largest adaptation reached by every port curve of every arm and seed."""
    reach = [max_adaptation(c) for by_seed in curves.values() for ports in by_seed.values() for c in ports]
    return float(fraction) * float(min(reach)) if reach else float("nan")


def matched_adaptation_comparison(
    curves: CurveSet,
    *,
    reference: str,
    controls: Sequence[str],
    levels: Sequence[float],
    seeds: Sequence[int] | None = None,
    include_origin: bool = True,
    rule: InterpolationRule = "linear",
    same_port_controls: Sequence[str] = (),
) -> dict[str, Any]:
    r"""Interference at common adaptation levels, compared across arms with paired seeds.

    Args:
        curves: ``arm -> seed -> list of port curves``, each a list of ``(adaptation, interference)``
            points from a learning-rate and step-count sweep. A seed's value at a level is the mean
            over its ports that reach the level.
        reference: arm compared against each control.
        controls: control arms.
        levels: adaptation levels $a^*$ (absolute, see :func:`adaptation_fraction`).
        seeds: seed order (default: sorted seeds of the reference arm).
        include_origin: anchor every curve at the unedited $(0, 0)$.
        rule: interpolation between the points of a curve, see :func:`interference_at_adaptation`.
        same_port_controls: controls whose curves belong, port by port, to the networks of the
            reference. They are also compared over the ports on which both reach the level
            (``vs_common_ports``, with the number of ports per seed), since a port that only one of the
            two brings to the level otherwise enters the mean of that one alone.

    Lower interference is better. A seed is dropped from a comparison when either arm does not
    reach the level there; the dropped seeds are listed. ``read_below_first_point`` counts, per arm, the
    curves whose reading at a level lies below their first measured point.
    """
    sd = [int(s) for s in (seeds if seeds is not None else sorted(curves[reference]))]
    out: dict[str, Any] = {"reference": reference, "controls": list(controls), "seeds": sd, "rule": rule, "levels": {}}

    def _ports(arm: str, s: int) -> Sequence[Sequence[Sequence[float]]]:
        by_seed = curves.get(arm, {})
        return by_seed.get(s, by_seed.get(str(s), []))  # type: ignore[call-overload]

    pvals: dict[str, float] = {}
    for lv in levels:
        lv_key = f"{float(lv):.4g}"
        per_arm: dict[str, list[float]] = {}
        per_port: dict[str, list[list[float]]] = {}
        for arm in [reference, *controls]:
            per_port[arm] = [
                [interference_at_adaptation(c, lv, include_origin=include_origin, rule=rule) for c in _ports(arm, s)] for s in sd
            ]
            per_arm[arm] = [finite_mean(v) for v in per_port[arm]]
        lv_out: dict[str, Any] = {
            "level": float(lv),
            "interference_per_seed": per_arm,
            "read_below_first_point": {
                arm: [
                    sum(read_below_first_point(c, lv) for s in sd for c in _ports(arm, s)),
                    sum(math.isfinite(v) for vals in per_port[arm] for v in vals),
                ]
                for arm in per_port
            },
            "vs": {},
        }
        for ctrl in controls:
            if ctrl == reference or ctrl not in curves:
                continue
            cmp = paired_vs_control(per_arm[reference], per_arm[ctrl], higher_is_better=False, seeds=sd)
            lv_out["vs"][ctrl] = cmp
            if cmp["status"] == "ok":
                pvals[f"{lv_key}||{ctrl}"] = float(cmp["p_two_sided"])
        for ctrl in same_port_controls:
            if ctrl not in per_port or ctrl == reference:
                continue
            pairs = [
                [(a, b) for a, b in zip(ref_p, ctrl_p, strict=True) if math.isfinite(a) and math.isfinite(b)]
                for ref_p, ctrl_p in zip(per_port[reference], per_port[ctrl])
            ]
            cmp = paired_vs_control(
                [finite_mean([a for a, _ in p]) for p in pairs], [finite_mean([b for _, b in p]) for p in pairs], higher_is_better=False, seeds=sd
            )
            lv_out.setdefault("vs_common_ports", {})[ctrl] = {**cmp, "ports_per_seed": [len(p) for p in pairs]}
        out["levels"][lv_key] = lv_out
    for key, p_adj in holm_adjust(pvals).items():
        lv_key, ctrl = key.split("||", 1)
        out["levels"][lv_key]["vs"][ctrl]["p_two_sided_holm"] = float(p_adj)
    out["holm_family_size"] = len(pvals)
    return out


def curves_from_sweep_points(
    points: Sequence[Mapping[str, Any]],
    *,
    group_keys: Sequence[str],
    adaptation_key: str = "adaptation",
    interference_key: str = "interference",
) -> dict[str, list[tuple[float, float]]]:
    """Group sweep points into ``(adaptation, interference)`` curves keyed by ``"/".join(group_keys)``."""
    out: dict[str, list[tuple[float, float]]] = {}
    for p in points:
        key = "/".join(str(p[k]) for k in group_keys)
        out.setdefault(key, []).append((float(p[adaptation_key]), float(p[interference_key])))
    return out


def render_matched_adaptation_markdown(result: Mapping[str, Any], *, title: str) -> list[str]:
    """Markdown table of a :func:`matched_adaptation_comparison` result."""
    rule = {
        "linear": "read by linear interpolation on the lower envelope of a curve, the unedited network included",
        "power": "read by interpolation in the logarithms of both quantities, and below the first measured point as proportional to the square of the adaptation",
    }[result.get("rule", "linear")]
    lines = [
        f"### {title}",
        "",
        f"Reference `{result['reference']}`; interference at matched target adaptation (lower is better), {rule}; Holm over `{result.get('holm_family_size', 0)}` tests. "
        "The last column counts the curves (reference / control) that are read below their first measured point, of those read at all.",
        "",
    ]
    lines.append("| Adaptation level | Control | Ref interference | Control interference | Control / ref | Ref better (k/n) | p two-sided | p Holm | Seeds dropped | Below first point |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for lv_key, lv in result["levels"].items():
        below = {arm: f"{k}/{n}" for arm, (k, n) in lv.get("read_below_first_point", {}).items()}
        rows = [(ctrl, c, "") for ctrl, c in lv["vs"].items()] + [(ctrl, c, ", common ports only") for ctrl, c in lv.get("vs_common_ports", {}).items()]
        for ctrl, c, note in rows:
            if c.get("status") != "ok":
                lines.append(f"| `{lv_key}` | `{ctrl}`{note} | n/a | n/a | n/a | 0/0 | n/a | n/a | `{c.get('seeds_dropped', [])}` | — |")
                continue
            ratio = c.get("ratio_b_over_a")
            holm = f"`{c['p_two_sided_holm']:.4f}`" if "p_two_sided_holm" in c else "—"
            lines.append(
                f"| `{lv_key}` | `{ctrl}`{note} | `{c['mean_a']:.4g}` | `{c['mean_b']:.4g}` | {'—' if ratio is None else f'`{ratio:.2f}`'} | `{c['a_wins']}/{c['n']}` "
                f"| `{c['p_two_sided']:.4f}` | {holm} | `{c['seeds_dropped']}` | {below.get(result['reference'], '—')} / {below.get(ctrl, '—')} |"
            )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# 3. Deepity-cure factorial
# ---------------------------------------------------------------------------

FACTORIAL_PREFIX = "fx"
FACTOR_LEVELS: dict[str, tuple[str, str]] = {
    "gen": ("madlibs", "llm"),  # generator: Mad-Libs concept-DAG realizer vs LLM mutator
    "band": ("tight", "loose"),  # naturalness band nu_hi
    "bank": ("clean", "raw"),  # SAE concept bank scrubbed vs raw
    "lex": ("clean", "raw"),  # realizer lexicon screened against clean vs raw triggers (Mad-Libs only)
}


def factorial_arm_name(gen: str, band: str, bank: str, lex: str | None = None) -> str:
    """Arm name encoding the factor levels, for example ``fx_madlibs_band-loose_bank-clean_lex-raw``.

    The lexicon factor exists only for the Mad-Libs realizer; LLM-mutator arms omit it.
    """
    for f, v in (("gen", gen), ("band", band), ("bank", bank)):
        if v not in FACTOR_LEVELS[f]:
            raise ValueError(f"{f}={v!r} not in {FACTOR_LEVELS[f]}")
    if gen == "madlibs":
        if lex not in FACTOR_LEVELS["lex"]:
            raise ValueError(f"Mad-Libs arms need lex in {FACTOR_LEVELS['lex']}, got {lex!r}")
        return f"{FACTORIAL_PREFIX}_{gen}_band-{band}_bank-{bank}_lex-{lex}"
    if lex is not None:
        raise ValueError("LLM-mutator arms have no lexicon factor")
    return f"{FACTORIAL_PREFIX}_{gen}_band-{band}_bank-{bank}"


def parse_factorial_arm_name(name: str) -> dict[str, str] | None:
    """Inverse of :func:`factorial_arm_name`; ``None`` for a non-factorial arm name."""
    parts = str(name).split("_")
    if len(parts) < 4 or parts[0] != FACTORIAL_PREFIX or parts[1] not in FACTOR_LEVELS["gen"]:
        return None
    out = {"gen": parts[1]}
    for tok in parts[2:]:
        if "-" not in tok:
            return None
        k, v = tok.split("-", 1)
        if k not in FACTOR_LEVELS or k == "gen" or v not in FACTOR_LEVELS[k]:
            return None
        out[k] = v
    need = {"band", "bank"} | ({"lex"} if out["gen"] == "madlibs" else set())
    if set(out) - {"gen"} != need:
        return None
    return out


def all_factorial_arm_names(*, include_llm: bool = True) -> list[str]:
    """The $2^3$ Mad-Libs cells and, optionally, the $2^2$ LLM-mutator cells."""
    names = [
        factorial_arm_name("madlibs", b, k, x)
        for b in FACTOR_LEVELS["band"]
        for k in FACTOR_LEVELS["bank"]
        for x in FACTOR_LEVELS["lex"]
    ]
    if include_llm:
        names += [factorial_arm_name("llm", b, k) for b in FACTOR_LEVELS["band"] for k in FACTOR_LEVELS["bank"]]
    return names


def factorial_effects(
    cell_values: Mapping[tuple[int, ...], Sequence[float]],
    factor_names: Sequence[str],
    *,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    r"""Main effects and interactions of a full $2^k$ factorial, per seed, with exact sign-flip tests.

    ``cell_values`` maps a level tuple $\ell \in \{0, 1\}^k$ to per-seed values (same seed order in
    every cell). With $s_f(\ell) = 2\ell_f - 1$, the effect of a factor subset $S$ in one seed is
    $$E_S = 2^{1-k} \sum_{\ell} \Big(\prod_{f \in S} s_f(\ell)\Big) y_\ell,$$
    so a main effect is the mean at level 1 minus the mean at level 0. Each effect is tested against
    zero across seeds with the exact sign-flip test; seeds with a non-finite value in any cell are
    dropped. Holm is applied over all $2^k - 1$ effects.
    """
    k = len(factor_names)
    cells = list(itertools.product((0, 1), repeat=k))
    missing = [c for c in cells if c not in cell_values]
    if missing:
        raise ValueError(f"factorial is incomplete; missing cells {missing}")
    mat = np.asarray([[float(v) for v in cell_values[c]] for c in cells], dtype=np.float64)  # (2^k, n_seeds)
    sd = list(seeds) if seeds is not None else list(range(mat.shape[1]))
    keep = np.all(np.isfinite(mat), axis=0)
    mat_k = mat[:, keep]
    out: dict[str, Any] = {
        "factors": list(factor_names),
        "seeds_used": [int(s) for s, kk in zip(sd, keep) if kk],
        "seeds_dropped": [int(s) for s, kk in zip(sd, keep) if not kk],
        "effects": {},
    }
    pvals: dict[str, float] = {}
    for r in range(1, k + 1):
        for subset in itertools.combinations(range(k), r):
            signs = np.asarray([np.prod([2 * c[f] - 1 for f in subset]) for c in cells], dtype=np.float64)
            eff = (signs @ mat_k) * (2.0 ** (1 - k)) if mat_k.size else np.zeros(0)
            name = "x".join(factor_names[f] for f in subset)
            if eff.size == 0:
                out["effects"][name] = {"status": "no_complete_seeds", "n": 0}
                continue
            test = exact_sign_flip_test(eff)
            lo, hi = paired_t_interval(eff)
            out["effects"][name] = {
                "status": "ok",
                "order": r,
                "per_seed": [float(x) for x in eff],
                "mean": float(eff.mean()),
                "ci_low": lo,
                "ci_high": hi,
                "n": int(eff.size),
                "positive": test["positive"],
                "negative": test["negative"],
                "p_two_sided": test["p_two_sided"],
                "min_attainable_p_two_sided": test["min_attainable_p_two_sided"],
            }
            pvals[name] = float(test["p_two_sided"])
    for name, p_adj in holm_adjust(pvals).items():
        out["effects"][name]["p_two_sided_holm"] = float(p_adj)
    return out


# ---------------------------------------------------------------------------
# 4. Blinded human audit: export, importer, Cohen's kappa
# ---------------------------------------------------------------------------

BLIND_ITEMS_FILE = "blinded_items.csv"
BLIND_KEY_FILE = "blinded_key.json"
BLIND_RUBRIC_FILE = "rubric_template.csv"
BLIND_CONCEPT_SHEET_FILE = "concept_sheet.csv"
BLIND_INSTRUCTIONS_FILE = "rubric_instructions.txt"
RUBRIC_COLUMNS = ("item_id", "text", "fluency", "concept_match", "notes")

_RUBRIC_INSTRUCTIONS = """Blinded audit rubric

Each row of blinded_items.csv is one generated text. Arm, seed, rank and concept are hidden; the
order is random and the item ids carry no information.

Pass 1 (fluency). Copy rubric_template.csv to ratings_<rater>.csv. For every item write
fluency = 1 if the text is a fluent, grammatical, non-degenerate English proposition and 0
otherwise. Do not open concept_sheet.csv during this pass.

Pass 2 (concept match). Open concept_sheet.csv, which lists the concept each item was filed under,
and write concept_match = 1 if the text is about that concept and 0 otherwise. Judge the meaning of
the sentence, not whether a trigger word appears.

Every item needs both columns filled with 0 or 1. Raters work independently. notes is optional.
"""


def export_blinded_audit(
    elites: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
    out_dir: str | Path,
    *,
    shuffle_seed: int,
    top_k: int = 16,
    text_key: str = "realized_text",
    concept_key: str = "concept_label",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Write the Top-``top_k`` elites of every arm and seed into one shuffled, label-free file.

    Files written to ``out_dir``:

    - ``blinded_items.csv``: ``item_id, text`` in a random order.
    - ``blinded_key.json``: ``item_id -> {arm, seed, rank, concept_label}`` (keep away from raters).
    - ``rubric_template.csv``: ``item_id, text, fluency, concept_match, notes`` with empty ratings.
    - ``concept_sheet.csv``: ``item_id, claimed_concept`` in a second, independent random order,
      for the concept-match pass only.
    - ``rubric_instructions.txt``.

    Item ids are random tokens drawn from ``shuffle_seed``; nothing in them encodes arm or seed.
    """
    rng = random.Random(int(shuffle_seed))
    rows: list[dict[str, Any]] = []
    for arm in sorted(elites):
        for seed in sorted(elites[arm], key=int):
            for rank, e in enumerate(list(elites[arm][seed])[: int(top_k)], start=1):
                text = str(e.get(text_key, e.get("text", ""))).strip()
                if not text:
                    continue
                rows.append(
                    {
                        "arm": str(arm),
                        "seed": int(seed),
                        "rank": int(e.get("rank", rank)),
                        "concept_label": str(e.get(concept_key, "")),
                        "text": text,
                    }
                )
    ids: set[str] = set()
    for r in rows:
        while True:
            tok = f"{rng.getrandbits(40):010x}"
            if tok not in ids:
                ids.add(tok)
                r["item_id"] = tok
                break
    order = list(range(len(rows)))
    rng.shuffle(order)
    concept_order = list(range(len(rows)))
    rng.shuffle(concept_order)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p_items = out / BLIND_ITEMS_FILE
    p_key = out / BLIND_KEY_FILE
    p_rubric = out / BLIND_RUBRIC_FILE
    p_concepts = out / BLIND_CONCEPT_SHEET_FILE
    p_instr = out / BLIND_INSTRUCTIONS_FILE
    with open(p_items, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "text"])
        for i in order:
            w.writerow([rows[i]["item_id"], rows[i]["text"]])
    with open(p_rubric, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(RUBRIC_COLUMNS))
        for i in order:
            w.writerow([rows[i]["item_id"], rows[i]["text"], "", "", ""])
    with open(p_concepts, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "claimed_concept"])
        for i in concept_order:
            w.writerow([rows[i]["item_id"], rows[i]["concept_label"]])
    key = {
        "schema": 1,
        "shuffle_seed": int(shuffle_seed),
        "top_k": int(top_k),
        "num_items": len(rows),
        "arms": sorted({r["arm"] for r in rows}),
        "extra": dict(extra or {}),
        "items": {
            r["item_id"]: {"arm": r["arm"], "seed": r["seed"], "rank": r["rank"], "concept_label": r["concept_label"], "text": r["text"]}
            for r in rows
        },
    }
    p_key.write_text(json.dumps(key, indent=2, sort_keys=True), encoding="utf-8")
    p_instr.write_text(_RUBRIC_INSTRUCTIONS, encoding="utf-8")
    return {
        "items_csv": str(p_items),
        "key_json": str(p_key),
        "rubric_csv": str(p_rubric),
        "concept_sheet_csv": str(p_concepts),
        "instructions_txt": str(p_instr),
        "num_items": str(len(rows)),
    }


def cohens_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    r"""Cohen's kappa between two raters on the same items.

    $\kappa = (p_o - p_e)/(1 - p_e)$ with observed agreement $p_o$ and chance agreement
    $p_e = \sum_c p_{A}(c)\, p_{B}(c)$ (Cohen 1960). NaN when $p_e = 1$ (both raters used one
    identical category throughout, where $\kappa$ is undefined) or when there are no items.
    """
    if len(a) != len(b):
        raise ValueError(f"raters rated different numbers of items: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted({*a, *b}, key=str)
    p_o = sum(1 for x, y in zip(a, b) if x == y) / n
    p_e = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in cats)
    if abs(1.0 - p_e) <= 1e-15:
        return float("nan")
    return float((p_o - p_e) / (1.0 - p_e))


def _read_rating_csv(path: str | Path) -> dict[str, dict[str, int | None]]:
    """Ratings per item id. A byte-order mark, as Excel writes it, is skipped; a sheet without a needed column is refused."""
    out: dict[str, dict[str, int | None]] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"item_id", "fluency", "concept_match"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: no column {sorted(missing)}; found {reader.fieldnames}")
        for row in reader:
            iid = str(row.get("item_id", "")).strip()
            if not iid:
                continue
            rec: dict[str, int | None] = {}
            for col in ("fluency", "concept_match"):
                raw = str(row.get(col, "") or "").strip()
                if raw == "":
                    rec[col] = None
                elif raw in ("0", "1"):
                    rec[col] = int(raw)
                else:
                    raise ValueError(f"{path}: item {iid} has {col}={raw!r}; expected 0, 1 or blank")
            if iid in out:
                raise ValueError(f"{path}: item {iid} rated twice")
            out[iid] = rec
    if not out:
        raise ValueError(f"{path}: no row with an item id")
    return out


def _rate(xs: Sequence[int]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def import_blinded_ratings(
    key_path: str | Path,
    rating_paths: Mapping[str, str | Path],
) -> dict[str, Any]:
    """Compute per-arm and per-(arm, seed) rates from filled rubrics, and Cohen's kappa between raters.

    Args:
        key_path: ``blinded_key.json`` written by :func:`export_blinded_audit`.
        rating_paths: ``rater name -> filled rubric CSV``.

    An item counts for a rater only if both its columns are filled; unrated items are counted and
    never imputed. ``pass`` means ``fluency == 1 and concept_match == 1``. Kappa is computed for
    each pair of raters on the items both rated. Raises on item ids that are not in the key.
    """
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    items: dict[str, dict[str, Any]] = key["items"]
    ratings = {name: _read_rating_csv(p) for name, p in rating_paths.items()}
    for name, rr in ratings.items():
        unknown = sorted(set(rr) - set(items))
        if unknown:
            raise ValueError(f"rater {name!r} rated item ids not in the key: {unknown[:5]}")

    def _complete(rec: Mapping[str, int | None] | None) -> bool:
        return rec is not None and rec.get("fluency") is not None and rec.get("concept_match") is not None

    per_rater: dict[str, Any] = {}
    for name, rr in ratings.items():
        by_arm: dict[str, dict[str, list[int]]] = {}
        by_arm_seed: dict[str, dict[str, dict[str, list[int]]]] = {}
        n_unrated = 0
        for iid, meta in items.items():
            rec = rr.get(iid)
            if not _complete(rec):
                n_unrated += 1
                continue
            assert rec is not None
            flu, cm = int(rec["fluency"]), int(rec["concept_match"])  # type: ignore[arg-type]
            for bucket in (
                by_arm.setdefault(meta["arm"], {"fluency": [], "concept_match": [], "pass": []}),
                by_arm_seed.setdefault(meta["arm"], {}).setdefault(str(meta["seed"]), {"fluency": [], "concept_match": [], "pass": []}),
            ):
                bucket["fluency"].append(flu)
                bucket["concept_match"].append(cm)
                bucket["pass"].append(int(flu == 1 and cm == 1))
        per_rater[name] = {
            "num_rated": len(items) - n_unrated,
            "num_unrated": n_unrated,
            "per_arm": {
                a: {"n": len(d["pass"]), **{f"{k}_rate": _rate(v) for k, v in d.items()}} for a, d in sorted(by_arm.items())
            },
            "per_arm_seed": {
                a: {s: {"n": len(d["pass"]), **{f"{k}_rate": _rate(v) for k, v in d.items()}} for s, d in sorted(sd.items(), key=lambda kv: int(kv[0]))}
                for a, sd in sorted(by_arm_seed.items())
            },
        }

    agreement: dict[str, Any] = {}
    names = sorted(ratings)
    for r1, r2 in itertools.combinations(names, 2):
        common = [i for i in items if _complete(ratings[r1].get(i)) and _complete(ratings[r2].get(i))]
        pair: dict[str, Any] = {"n_common": len(common)}
        for col in ("fluency", "concept_match"):
            a = [ratings[r1][i][col] for i in common]
            b = [ratings[r2][i][col] for i in common]
            pair[f"kappa_{col}"] = cohens_kappa(a, b)
            pair[f"raw_agreement_{col}"] = float(sum(1 for x, y in zip(a, b) if x == y) / len(a)) if a else float("nan")
        pa = [int(ratings[r1][i]["fluency"] == 1 and ratings[r1][i]["concept_match"] == 1) for i in common]
        pb = [int(ratings[r2][i]["fluency"] == 1 and ratings[r2][i]["concept_match"] == 1) for i in common]
        pair["kappa_pass"] = cohens_kappa(pa, pb)
        agreement[f"{r1}__vs__{r2}"] = pair

    # Rater-averaged per-arm rates over items every rater completed.
    all_complete = [i for i in items if all(_complete(ratings[n].get(i)) for n in names)] if names else []
    consensus: dict[str, dict[str, list[float]]] = {}
    for iid in all_complete:
        arm = items[iid]["arm"]
        d = consensus.setdefault(arm, {"fluency": [], "concept_match": [], "pass": [], "pass_all_raters": []})
        flus = [ratings[n][iid]["fluency"] for n in names]
        cms = [ratings[n][iid]["concept_match"] for n in names]
        passes = [int(f == 1 and c == 1) for f, c in zip(flus, cms)]
        d["fluency"].append(float(np.mean(flus)))
        d["concept_match"].append(float(np.mean(cms)))
        d["pass"].append(float(np.mean(passes)))
        d["pass_all_raters"].append(float(all(passes)))
    return {
        "key_num_items": len(items),
        "raters": names,
        "per_rater": per_rater,
        "inter_rater": agreement,
        "rater_mean_per_arm": {
            a: {"n_items_all_raters": len(d["pass"]), **{f"{k}_rate": _rate(v) for k, v in d.items()}}  # type: ignore[arg-type]
            for a, d in sorted(consensus.items())
        },
    }

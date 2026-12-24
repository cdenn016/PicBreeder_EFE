r"""Registered Paper 2 hypothesis H4 gates, scored as written (stage 2 decisions, addendum of 2026-12-10).

The registered row is H4 of the master research plan (``00_MASTER_RESEARCH_PLAN.md``, section 5.3,
line 320). Every clause is scored from per-seed statistics the Phase 1 Track 1 script already
computes; nothing here trains or evaluates a model.

Confirmation (all must hold for GO):

* ``C1_lossless``: every ``LayerizedDAG`` port satisfies $\max|\Delta| \le 10^{-5}$.
* ``C2_novel_maps_vs_sgd`` and ``C2_novel_maps_vs_relu``: the twin has at least $2.5\times$ the
  Cascading EFE novel-map fraction, $\bar n_{\text{twin}} / \bar n_{\text{EFE}} \ge 2.5$ (ratio of
  seed means).
* ``C3_pca_vs_sgd`` and ``C3_pca_vs_relu``: lower PCA symmetry energy $L_{\mathcal G}$ than the twin on
  at least $\lceil 0.8 n \rceil$ of the $n$ paired seeds (4 of 5 at $n=5$, 8 of 10 at $n=10$).
* ``C4_jitter_vs_sgd`` / ``C4_jitter_vs_relu``: lower mean active mid-sweep jitter than the twin;
  ``C4_fact_r_vs_sgd`` / ``C4_fact_r_vs_relu``: higher mean active $\mathrm{Fact}(r)$. The row gives no
  seed count for these, so the seed means are compared.
* ``C5_adam_forgetting``: under Adam on compatible edits, Sparse-DAG held-out forgetting is below the
  dense SGD twin and below dense UFR+X, each on at least $\lceil 0.8 n \rceil$ seeds.
* ``C5_incompatible_dissociation``: the advantage fails specifically on the incompatible control. The
  row does not say how; the script's own rule is used unchanged: with
  $\rho_e = \bar m_{\text{SGD twin}} / \bar m_{\text{Sparse}}$ the forgetting ratio on edit $e$ and
  $a_e$ the mean in-mask adaptation ratio, the dissociation holds iff
  $\rho_{\text{compat}} > 1.25\,\rho_{\text{incompat}}$ or
  ($a^{\text{Sparse}}_{\text{incompat}} > 1.5\,a^{\text{Sparse}}_{\text{compat}}$ and
  $a^{\text{Sparse}}_{\text{incompat}} > a^{\text{SGD twin}}_{\text{incompat}}$).

Refutation (any one firing gives NO-GO):

* ``R1_sgd_twin_matches``: the parity dense SGD twin "matches", the plan's own definition: novel-map
  ratio $\bar n_{\text{twin}} / \bar n_{\text{EFE}} \le 1.3$ AND PCA $L_{\mathcal G}$ paired exact
  sign-flip $p_{\text{two-sided}} > 0.25$.
* ``R2_forgetting_fails``: Sparse-DAG fails to beat both dense SGD and dense UFR+X (Adam, compatible,
  at least $\lceil 0.8 n \rceil$ seeds each), the negation of ``C5_adam_forgetting``.
* ``R3_dissociation_fails``: the negation of ``C5_incompatible_dissociation``.
* ``R4_fixed_goal_matches``: Fixed-Goal evolution matches UFR. The only interpretive step: the
  definition of R1 applied unchanged with the Fixed-Goal arm's evolved circuits in place of the SGD
  twin, $\bar n_{\text{FG}} / \bar n_{\text{EFE}} \le 1.3$ AND PCA $p_{\text{two-sided}} > 0.25$
  (Cascading versus Fixed-Goal, paired on seeds).

Verdict: NO-GO if any refutation clause fires; GO if every confirmation clause passes and every
refutation clause is evaluated and clear; PARTIAL otherwise. A clause whose inputs are missing, or
whose seeds are all non-finite, is ``undetermined``: it never passes, never fires, and keeps the
verdict from GO.

Inputs are the ``seed_metric_values`` block of the script's stage 2 controls
(``metric -> label -> per-seed value``, labels ``cascading_efe``, ``cascading_efe:sgd_twin``,
``cascading_efe:relu_twin``, ``fixed_goal``). In that block the novel-map, forgetting and adaptation
metrics are parity-filtered (a port enters a seed mean only when both its SGD and ReLU twins reach
$R^2 \ge 0.99$ and PSNR $\ge 38$ dB, and a seed with no such port is NaN and dropped from the pair);
PCA symmetry energy, $\mathrm{Fact}(r)$ and sweep jitter use every port. Paired tests use
:func:`llm_efe_picbreeder.diagnostics.stage2_controls.paired_vs_control` (exact sign-flip test and
paired t interval of ``efe_picbreeder.stats``), which drops seeds with a non-finite value on either side.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from llm_efe_picbreeder.diagnostics.stage2_controls import paired_vs_control

REF = "cascading_efe"
SGD = "cascading_efe:sgd_twin"
RELU = "cascading_efe:relu_twin"
FIXED_GOAL = "fixed_goal"

NOVEL_RATIO_CONFIRM = 2.5
MATCH_NOVEL_RATIO_MAX = 1.3
MATCH_PCA_P_MIN = 0.25
WIN_FRACTION = 0.8
LAYERIZE_ATOL = 1e-5

PARITY_FILTERED_METRICS: tuple[str, ...] = (
    "novel_map_fraction",
    "forgetting_compat_concept_adam",
    "forgetting_compat_concept_adam_dense_ufr_x",
    "forgetting_incompat_xor_adam",
    "adapt_ratio_compat_concept_adam",
    "adapt_ratio_incompat_xor_adam",
)


def required_wins(n: int, fraction: float = WIN_FRACTION) -> int:
    r"""Seeds a paired comparison must win, $\lceil f n \rceil$ (4 of 5 and 8 of 10 at $f = 0.8$)."""
    return int(math.ceil(fraction * n - 1e-9))


def null_pass_rate(n: int, fraction: float = WIN_FRACTION) -> float:
    r"""Probability that a comparison without a difference reaches :func:`required_wins`.

    With $k = \lceil f n \rceil$ this is $2^{-n} \sum_{j \ge k} \binom{n}{j}$: 0.1875 at $n = 5$ and 0.0547 at $n = 10$
    for $f = 0.8$. It holds for independent seeds without ties, on which each side is ahead with probability one half.
    """
    k = required_wins(n, fraction)
    return float(sum(math.comb(int(n), j) for j in range(k, int(n) + 1)) / 2 ** int(n))


def _values(metric_values: Mapping[str, Mapping[str, Sequence[float]]], metric: str, label: str) -> list[float] | None:
    by = metric_values.get(metric)
    if not by or label not in by:
        return None
    return [float(v) if v is not None else float("nan") for v in by[label]]


def _common_means(columns: Sequence[Sequence[float]], seeds: Sequence[int]) -> tuple[list[float], dict[str, Any]]:
    """Mean of every column over the seeds that are finite in all of them; NaN if there is no such seed or the lengths differ."""
    if len({len(c) for c in columns}) != 1:
        return [float("nan")] * len(columns), {"status": "unpaired"}
    arr = np.asarray(columns, dtype=np.float64)  # (columns, seeds)
    keep = np.isfinite(arr).all(axis=0)
    info = {"seeds_used": [int(s) for s, k in zip(seeds, keep) if k], "seeds_dropped": [int(s) for s, k in zip(seeds, keep) if not k]}
    return ([float(m) for m in arr[:, keep].mean(axis=1)] if keep.any() else [float("nan")] * len(columns)), info


def _paired(ref: Sequence[float], ctrl: Sequence[float], *, higher_is_better: bool, seeds: Sequence[int]) -> dict[str, Any]:
    if len(ref) != len(ctrl):
        return {"status": "unpaired", "n": 0}
    return paired_vs_control(ref, ctrl, higher_is_better=higher_is_better, seeds=seeds)


def _ratio_of_means(num: Sequence[float], den: Sequence[float], seeds: Sequence[int]) -> tuple[float | None, dict[str, Any]]:
    """Ratio of seed means over seeds finite on both sides; ``inf`` for a zero denominator, ``None`` if undefined."""
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    info: dict[str, Any] = {"seeds_used": [int(s) for s, k in zip(seeds, keep) if k],
                            "seeds_dropped": [int(s) for s, k in zip(seeds, keep) if not k]}
    if not keep.any():
        return None, info
    m_num, m_den = float(a[keep].mean()), float(b[keep].mean())
    info.update(mean_numerator=m_num, mean_denominator=m_den)
    if abs(m_den) <= 1e-15:
        return (math.inf if m_num > 1e-15 else None), info
    return m_num / m_den, info


def _clause(cid: str, kind: str, text: str, result: bool | None, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """``result`` is True (passes / fires), False (fails / clear) or None (undetermined)."""
    if kind == "confirmation":
        status = {True: "pass", False: "fail", None: "undetermined"}[result]
    else:
        status = {True: "fires", False: "clear", None: "undetermined"}[result]
    return {"id": cid, "kind": kind, "text": text, "status": status, "inputs": dict(inputs)}


def _novel_ratio_clause(mv: Mapping[str, Any], ctrl: str, seeds: Sequence[int]) -> tuple[float | None, dict[str, Any]]:
    a = _values(mv, "novel_map_fraction", ctrl)
    r = _values(mv, "novel_map_fraction", REF)
    if a is None or r is None or len(a) != len(r):
        return None, {"missing": "novel_map_fraction for " + (ctrl if a is None else REF)}
    ratio, info = _ratio_of_means(a, r, seeds)
    info["ratio_ctrl_over_efe"] = ratio
    return ratio, info


def _match_clause(mv: Mapping[str, Any], ctrl: str, seeds: Sequence[int]) -> tuple[bool | None, dict[str, Any]]:
    """The plan's definition of "matches": novel-map ratio at most 1.3 AND PCA two-sided p above 0.25."""
    ratio, n_info = _novel_ratio_clause(mv, ctrl, seeds)
    r_pca = _values(mv, "pca_active_sym_energy", REF)
    c_pca = _values(mv, "pca_active_sym_energy", ctrl)
    inputs: dict[str, Any] = {"novel_map": n_info, "novel_ratio_max": MATCH_NOVEL_RATIO_MAX, "pca_p_min": MATCH_PCA_P_MIN}
    if r_pca is None or c_pca is None:
        inputs["pca"] = {"missing": "pca_active_sym_energy for " + (REF if r_pca is None else ctrl)}
        p = None
    else:
        cmp = _paired(r_pca, c_pca, higher_is_better=False, seeds=seeds)
        inputs["pca"] = cmp
        p = float(cmp["p_two_sided"]) if cmp.get("status") == "ok" else None
    novel_part = None if ratio is None else bool(ratio <= MATCH_NOVEL_RATIO_MAX)
    # Amendment 2026-12-15 (audit L3): "matches" now means "not significantly worse". A control whose mean
    # PCA energy is at most UFR's (lower is better) matches it whatever the p-value; before, a control
    # significantly better on PCA failed to match. Both means run over the seeds of the paired test.
    if p is None or not math.isfinite(p):
        pca_part = None
    else:
        ctrl_at_least_as_good = bool(cmp["mean_b"] <= cmp["mean_a"])
        pca_part = bool(ctrl_at_least_as_good or p > MATCH_PCA_P_MIN)
    inputs["novel_part"] = novel_part
    inputs["pca_part"] = pca_part
    # AND with three-valued logic: one known False decides; otherwise any unknown leaves it undetermined.
    if novel_part is False or pca_part is False:
        return False, inputs
    if novel_part is None or pca_part is None:
        return None, inputs
    return True, inputs


def _wins_clause(mv: Mapping[str, Any], metric: str, ref_label: str, ctrl_metric: str, ctrl_label: str,
                 seeds: Sequence[int], *, higher_is_better: bool) -> tuple[bool | None, dict[str, Any]]:
    r = _values(mv, metric, ref_label)
    c = _values(mv, ctrl_metric, ctrl_label)
    if r is None or c is None:
        return None, {"missing": f"{metric}[{ref_label}]" if r is None else f"{ctrl_metric}[{ctrl_label}]"}
    cmp = _paired(r, c, higher_is_better=higher_is_better, seeds=seeds)
    if cmp.get("status") != "ok":
        return None, {"comparison": cmp}
    k = required_wins(int(cmp["n"]))
    return bool(int(cmp["a_wins"]) >= k), {"comparison": cmp, "required_wins": k, "wins": int(cmp["a_wins"]), "n": int(cmp["n"])}


def _mean_clause(mv: Mapping[str, Any], metric: str, ctrl: str, seeds: Sequence[int], *, higher_is_better: bool) -> tuple[bool | None, dict[str, Any]]:
    r = _values(mv, metric, REF)
    c = _values(mv, metric, ctrl)
    if r is None or c is None:
        return None, {"missing": f"{metric}[{REF if r is None else ctrl}]"}
    cmp = _paired(r, c, higher_is_better=higher_is_better, seeds=seeds)
    if cmp.get("status") != "ok":
        return None, {"comparison": cmp}
    better = cmp["mean_a"] > cmp["mean_b"] if higher_is_better else cmp["mean_a"] < cmp["mean_b"]
    return bool(better), {"comparison": cmp}


def _dissociation(mv: Mapping[str, Any], seeds: Sequence[int]) -> tuple[bool | None, dict[str, Any]]:
    need = {
        "compat_sparse": ("forgetting_compat_concept_adam", REF),
        "compat_sgdtwin": ("forgetting_compat_concept_adam", SGD),
        "incompat_sparse": ("forgetting_incompat_xor_adam", REF),
        "incompat_sgdtwin": ("forgetting_incompat_xor_adam", SGD),
        "compat_sparse_adapt": ("adapt_ratio_compat_concept_adam", REF),
        "incompat_sparse_adapt": ("adapt_ratio_incompat_xor_adam", REF),
        "incompat_sgdtwin_adapt": ("adapt_ratio_incompat_xor_adam", SGD),
    }
    vals: dict[str, list[float]] = {}
    missing = []
    for key, (metric, label) in need.items():
        v = _values(mv, metric, label)
        if v is None:
            missing.append(f"{metric}[{label}]")
        else:
            vals[key] = v
    if missing:
        return None, {"missing": missing}
    rho_c, info_c = _ratio_of_means(vals["compat_sgdtwin"], vals["compat_sparse"], seeds)
    rho_i, info_i = _ratio_of_means(vals["incompat_sgdtwin"], vals["incompat_sparse"], seeds)
    (a_c, a_i, a_i_sgd), info_a = _common_means(
        [vals["compat_sparse_adapt"], vals["incompat_sparse_adapt"], vals["incompat_sgdtwin_adapt"]], seeds
    )
    inputs = {"rho_compat": rho_c, "rho_incompat": rho_i, "rho_compat_seeds": info_c, "rho_incompat_seeds": info_i,
              "adapt_sparse_compat": a_c, "adapt_sparse_incompat": a_i, "adapt_sgdtwin_incompat": a_i_sgd, "adapt_seeds": info_a}
    ratio_part: bool | None
    if rho_c is None or rho_i is None:
        ratio_part = None
    else:
        ratio_part = bool(rho_c > 1.25 * rho_i)
    if all(math.isfinite(x) for x in (a_c, a_i, a_i_sgd)):
        adapt_part: bool | None = bool(a_i > 1.5 * a_c and a_i > a_i_sgd)
    else:
        adapt_part = None
    inputs.update(ratio_part=ratio_part, adapt_part=adapt_part)
    # OR with three-valued logic.
    if ratio_part is True or adapt_part is True:
        return True, inputs
    if ratio_part is None or adapt_part is None:
        return None, inputs
    return False, inputs


def _negate(x: bool | None) -> bool | None:
    return None if x is None else (not x)


def score_h4_gates(
    metric_values: Mapping[str, Mapping[str, Sequence[float]]],
    seeds: Sequence[int],
    *,
    max_layerize_diff: float | None,
    layerize_atol: float = LAYERIZE_ATOL,
) -> dict[str, Any]:
    r"""Score the registered H4 row for one teacher and return ``GO`` / ``PARTIAL`` / ``NO-GO``.

    Args:
        metric_values: ``metric -> label -> per-seed value`` (the script's ``seed_metric_values``;
            NaN where a seed has no parity port). Metrics used: ``novel_map_fraction``,
            ``pca_active_sym_energy``, ``active_mid_sweep_jitter``, ``active_fact_r``,
            ``forgetting_compat_concept_adam``, ``forgetting_compat_concept_adam_dense_ufr_x``,
            ``forgetting_incompat_xor_adam``, ``adapt_ratio_compat_concept_adam`` and
            ``adapt_ratio_incompat_xor_adam``.
        seeds: seed order of every value list.
        max_layerize_diff: largest $\max|\Delta|$ over every port of every arm (``None`` if unknown).
        layerize_atol: the lossless-port tolerance.

    Returns:
        ``{"verdict", "clauses", "fired_refutations", "failed_confirmations", "undetermined", ...}``
        where every clause lists its inputs.
    """
    mv = metric_values
    sd = [int(s) for s in seeds]
    clauses: list[dict[str, Any]] = []

    # C1 lossless ports.
    if max_layerize_diff is None or not math.isfinite(float(max_layerize_diff)):
        c1: bool | None = None
    else:
        c1 = bool(float(max_layerize_diff) <= layerize_atol)
    clauses.append(_clause("C1_lossless", "confirmation", "every LayerizedDAG port has max|Delta| <= 1e-5", c1,
                           {"max_layerize_diff": max_layerize_diff, "atol": layerize_atol}))

    # C2 novel maps (parity-filtered).
    for tw, name in ((SGD, "sgd"), (RELU, "relu")):
        ratio, info = _novel_ratio_clause(mv, tw, sd)
        res = None if ratio is None else bool(ratio >= NOVEL_RATIO_CONFIRM)
        clauses.append(_clause(f"C2_novel_maps_vs_{name}", "confirmation",
                               f"{name} twin has >= 2.5x the EFE novel-map fraction (ratio of seed means, parity-filtered)",
                               res, {**info, "threshold": NOVEL_RATIO_CONFIRM}))

    # C3 PCA symmetry energy on >= ceil(0.8 n) seeds.
    for tw, name in ((SGD, "sgd"), (RELU, "relu")):
        res, info = _wins_clause(mv, "pca_active_sym_energy", REF, "pca_active_sym_energy", tw, sd, higher_is_better=False)
        clauses.append(_clause(f"C3_pca_vs_{name}", "confirmation",
                               f"lower PCA symmetry energy than the {name} twin on >= ceil(0.8 n) seeds", res, info))

    # C4 jitter and Fact(r) (seed means).
    for tw, name in ((SGD, "sgd"), (RELU, "relu")):
        res, info = _mean_clause(mv, "active_mid_sweep_jitter", tw, sd, higher_is_better=False)
        clauses.append(_clause(f"C4_jitter_vs_{name}", "confirmation", f"lower mean active sweep jitter than the {name} twin", res, info))
        res, info = _mean_clause(mv, "active_fact_r", tw, sd, higher_is_better=True)
        clauses.append(_clause(f"C4_fact_r_vs_{name}", "confirmation", f"higher mean active Fact(r) than the {name} twin", res, info))

    # C5 Adam UFR+X double dissociation (parity-filtered).
    w_sgd, i_sgd = _wins_clause(mv, "forgetting_compat_concept_adam", REF, "forgetting_compat_concept_adam", SGD, sd,
                                higher_is_better=False)
    w_ufrx, i_ufrx = _wins_clause(mv, "forgetting_compat_concept_adam", REF, "forgetting_compat_concept_adam_dense_ufr_x",
                                  REF, sd, higher_is_better=False)
    if w_sgd is False or w_ufrx is False:
        c5a: bool | None = False
    elif w_sgd is None or w_ufrx is None:
        c5a = None
    else:
        c5a = True
    c5a_inputs = {"vs_dense_sgd_twin": {"result": w_sgd, **i_sgd}, "vs_dense_ufr_x": {"result": w_ufrx, **i_ufrx}}
    clauses.append(_clause("C5_adam_forgetting", "confirmation",
                           "Adam, compatible edits: Sparse-DAG forgets less than dense SGD twin AND dense UFR+X on >= ceil(0.8 n) seeds each",
                           c5a, c5a_inputs))
    c5b, c5b_inputs = _dissociation(mv, sd)
    clauses.append(_clause("C5_incompatible_dissociation", "confirmation",
                           "the Sparse-DAG advantage fails specifically on the incompatible control (script rule)", c5b, c5b_inputs))

    # Refutations.
    r1, r1_inputs = _match_clause(mv, SGD, sd)
    clauses.append(_clause("R1_sgd_twin_matches", "refutation",
                           "parity dense SGD twin matches: novel-map ratio <= 1.3 AND PCA two-sided p > 0.25", r1, r1_inputs))
    clauses.append(_clause("R2_forgetting_fails", "refutation",
                           "Sparse-DAG fails to beat both dense SGD and dense UFR+X (Adam, compatible, >= ceil(0.8 n) seeds)",
                           _negate(c5a), c5a_inputs))
    clauses.append(_clause("R3_dissociation_fails", "refutation", "Sparse-DAG fails the incompatible-control dissociation",
                           _negate(c5b), c5b_inputs))
    r4, r4_inputs = _match_clause(mv, FIXED_GOAL, sd)
    clauses.append(_clause("R4_fixed_goal_matches", "refutation",
                           "Fixed-Goal evolution matches UFR: the R1 definition with Fixed-Goal in place of the SGD twin "
                           "(Fixed-Goal / EFE novel-map ratio <= 1.3 AND PCA two-sided p > 0.25)", r4, r4_inputs))

    fired = [c["id"] for c in clauses if c["kind"] == "refutation" and c["status"] == "fires"]
    failed = [c["id"] for c in clauses if c["kind"] == "confirmation" and c["status"] == "fail"]
    undetermined = [c["id"] for c in clauses if c["status"] == "undetermined"]
    if fired:
        verdict = "NO-GO"
    elif not failed and not undetermined:
        verdict = "GO"
    else:
        verdict = "PARTIAL"
    return {
        "verdict": verdict,
        "seeds": sd,
        "fired_refutations": fired,
        "failed_confirmations": failed,
        "undetermined": undetermined,
        "parity_filtered_metrics": list(PARITY_FILTERED_METRICS),
        "win_fraction": WIN_FRACTION,
        "clauses": clauses,
    }


def combine_h4_verdicts(verdicts: Mapping[str, str]) -> str:
    """Overall verdict over teachers: NO-GO if any is NO-GO, GO if all are GO, PARTIAL otherwise (and if none)."""
    vals = list(verdicts.values())
    if any(v == "NO-GO" for v in vals):
        return "NO-GO"
    if vals and all(v == "GO" for v in vals):
        return "GO"
    return "PARTIAL"

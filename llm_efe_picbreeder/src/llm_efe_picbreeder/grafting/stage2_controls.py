"""Stage 2 controls for the Paper 3 Suite A and Suite B scripts.

The four P3 scripts (``run_p3_suite_{a,b}_gemma{2,3}.py``) differ in protocol (see
``docs/p3-protocol-differences.md``); the controls here do not depend on those differences and are wired
into all four scripts identically:

1. ``FrozenBaseAdapter``: the no-adapter (frozen base) arm, evaluated through the same path as every other
   arm, plus ``lift_above_base_block`` to report every arm above the base with
   ``efe_picbreeder.stats.lift_over_base``.
2. Matched-lift Pareto helpers: ``build_pareto_grid``, ``pareto_frontier``, ``interpolate_at_lift`` and
   ``compare_at_matched_lift`` compare arms at equal current-task lift instead of at unequal lift.
3. ``ValidationEarlyStopper``: one validation-based model selector for every trained arm, with the same
   evaluation cadence and patience for all arms.
4. ``audit_leakage_beyond_hashes``: near-duplicate diagnostics that a hash audit misses (shared leading
   words, reused coined entities, effective number of unique test continuations). Report only.
5. ``resolve_suite_a_dataset_seed``: lets the Suite A dataset seed follow the run seed on request.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from efe_picbreeder.stats import lift_over_base, paired_comparison

NO_ADAPTER_ARM = "no_adapter"
DEFAULT_SUITE_A_DATASET_SEED = 42
VAL_STOP_EVERY_DEFAULT = 5
VAL_STOP_PATIENCE_DEFAULT = 3


# ---------------------------------------------------------------------------
# 1. No-adapter (frozen base) arm
# ---------------------------------------------------------------------------


class FrozenBaseAdapter(nn.Module):
    r"""The frozen base model as an arm: $h \mapsto h$ with no parameters.

    It accepts the call signatures the P3 scripts use for adapters (``mod(h, content_mask)``,
    ``mod(h, content_mask, u_coords=..., h_norm=...)``, ``mod.forward_detailed(...)``) and returns the
    hidden state unchanged, so the no-adapter row runs through exactly the evaluation code of the other arms.
    """

    def forward(self, hidden: torch.Tensor, content_mask: torch.Tensor | None = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        return hidden

    def num_trainable_parameters(self) -> int:
        return 0

    def num_active_parameters(self) -> int:
        return 0


def lift_above_base_block(
    per_arm: Mapping[str, Sequence[float]],
    base: Sequence[float] | float,
    *,
    metric: str,
) -> dict[str, dict[str, Any]]:
    r"""Per-arm lift above the frozen base, $\Delta_s = x_{\mathrm{arm},s} - x_{\mathrm{base},s}$, with a paired test.

    Wraps ``efe_picbreeder.stats.lift_over_base`` for every arm. ``base`` is the no-adapter row's per-seed
    values (or a scalar). An arm whose values cannot be tested (non-finite, length mismatch) gets an ``error``
    entry instead of a fabricated number.
    """
    out: dict[str, dict[str, Any]] = {}
    for arm, vals in per_arm.items():
        try:
            out[arm] = {"metric": str(metric), **lift_over_base(list(vals), base if isinstance(base, (int, float)) else list(base))}
        except ValueError as exc:
            out[arm] = {"metric": str(metric), "error": str(exc)}
    return out


# ---------------------------------------------------------------------------
# 2. Matched-lift Pareto sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParetoSweepPoint:
    """One sweep setting: ``knob`` is ``rho_mult`` (UFR graft cap), ``steps_mult`` or ``lr_mult`` (baselines)."""

    knob: str
    value: float

    @property
    def label(self) -> str:
        return f"{self.knob}={self.value:g}"


def build_pareto_grid(
    *,
    rho_mults: Sequence[float] = (),
    step_mults: Sequence[float] = (),
    lr_mults: Sequence[float] = (),
) -> list[ParetoSweepPoint]:
    """Grid of one-knob-at-a-time sweep settings. Multiplier 1.0 reproduces the main run and is skipped."""
    pts: list[ParetoSweepPoint] = []
    for knob, vals in (("rho_mult", rho_mults), ("steps_mult", step_mults), ("lr_mult", lr_mults)):
        for v in vals:
            fv = float(v)
            if not (math.isfinite(fv) and fv > 0.0):
                raise ValueError(f"{knob} multipliers must be finite and positive, got {v!r}")
            if fv != 1.0:
                pts.append(ParetoSweepPoint(knob, fv))
    return pts


def pareto_record(
    *,
    arm: str,
    knob: str,
    value: float,
    lift: float,
    forget_kl: float | None,
    collateral_kl: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Uniform record of one sweep point: (current-task lift, forgetting KL, collateral KL)."""
    rec: dict[str, Any] = {
        "arm": str(arm),
        "knob": str(knob),
        "value": float(value),
        "lift": float(lift),
        "forget_kl": None if forget_kl is None else float(forget_kl),
        "collateral_kl": float(collateral_kl),
    }
    if extra:
        rec.update(dict(extra))
    return rec


def _finite_points(points: Iterable[Mapping[str, Any]], metric: str, lift_key: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in points:
        lv, mv = p.get(lift_key), p.get(metric)
        if lv is None or mv is None:
            continue
        lf, mf = float(lv), float(mv)
        if math.isfinite(lf) and math.isfinite(mf):
            out.append((lf, mf))
    return out


def pareto_frontier(
    points: Iterable[Mapping[str, Any]], *, metric: str, lift_key: str = "lift"
) -> list[tuple[float, float]]:
    r"""Swept points on the monotone lower envelope $m^*(t) = \min_{\ell \ge t} m(\ell)$ of (lift, metric).

    A swept point $(\ell, m)$ is kept when $m = m^*(\ell)$, i.e. no higher-lift point has a strictly smaller
    metric. Equal-metric points at lower lift are kept, so a flat or all-zero sweep keeps its full lift range
    instead of collapsing to its top point. Returned sorted by increasing lift; along it the metric is
    non-decreasing. Duplicate lifts keep the smallest metric.
    """
    pts = sorted(_finite_points(points, metric, lift_key), key=lambda t: (-t[0], t[1]))
    front: list[tuple[float, float]] = []
    best_metric = math.inf
    for lf, mf in pts:  # descending lift: keep a point unless a higher-lift point has a strictly smaller metric
        if front and lf == front[-1][0]:
            continue  # same lift, larger or equal metric: the sort already kept the smallest
        if mf <= best_metric:
            front.append((lf, mf))
            best_metric = mf
    return sorted(front)


def interpolate_at_lift(
    points: Iterable[Mapping[str, Any]], target_lift: float, *, metric: str, lift_key: str = "lift", power_law: bool = False
) -> float:
    r"""Metric on the Pareto frontier at ``target_lift`` by linear interpolation in lift.

    ``power_law`` takes the metric as a power of the lift between two swept points, i.e. interpolates $\ln m$ linearly in
    $\ln\ell$, where both ends are positive. For a small edit $\delta$ the lift grows like $\delta$ and a KL like
    $\delta^2$, so the straight chord in the KL lies above the curve. Where the metric grows more slowly than the lift, as
    on a plateau of rounding, the chord lies below it.
    Returns NaN when ``target_lift`` lies outside the lift range the frontier covers: no extrapolation.
    """
    front = pareto_frontier(points, metric=metric, lift_key=lift_key)
    t = float(target_lift)
    if not front or not math.isfinite(t) or t < front[0][0] or t > front[-1][0]:
        return math.nan
    for (l0, m0), (l1, m1) in zip(front, front[1:]):
        if l0 <= t <= l1:
            if l1 == l0:
                return float(min(m0, m1))
            w = (t - l0) / (l1 - l0)
            if power_law and min(l0, m0, m1) > 0.0:
                return float(m0 * (t / l0) ** (math.log(m1 / m0) / math.log(l1 / l0)))
            return float(m0 + w * (m1 - m0))
    return float(front[0][1])  # single-point frontier with t == its lift


def matched_lift_targets(
    points_a_by_seed: Mapping[Any, Sequence[Mapping[str, Any]]],
    points_b_by_seed: Mapping[Any, Sequence[Mapping[str, Any]]],
    *,
    metric: str,
    n_targets: int = 5,
    lift_key: str = "lift",
) -> list[float]:
    """Evenly spaced lifts inside the range that both arms' frontiers cover on every shared seed."""
    lo, hi = -math.inf, math.inf
    seeds = [s for s in points_a_by_seed if s in points_b_by_seed]
    for s in seeds:
        for pts in (points_a_by_seed[s], points_b_by_seed[s]):
            fr = pareto_frontier(pts, metric=metric, lift_key=lift_key)
            if not fr:
                return []
            lo, hi = max(lo, fr[0][0]), min(hi, fr[-1][0])
    if not seeds or not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        return []
    if n_targets <= 1 or hi == lo:
        return [float(0.5 * (lo + hi))]
    return [float(lo + (hi - lo) * i / (n_targets - 1)) for i in range(int(n_targets))]


def compare_at_matched_lift(
    points_a_by_seed: Mapping[Any, Sequence[Mapping[str, Any]]],
    points_b_by_seed: Mapping[Any, Sequence[Mapping[str, Any]]],
    *,
    metric: str,
    target_lifts: Sequence[float] | None = None,
    lift_key: str = "lift",
    n_targets: int = 5,
) -> dict[str, Any]:
    r"""Paired comparison of arm A against arm B on ``metric`` (lower is better) at equal current-task lift.

    For each seed $s$ and target lift $\ell$, $m_{A,s}(\ell)$ and $m_{B,s}(\ell)$ are read off each arm's
    Pareto frontier by linear interpolation; seeds where either value is undefined (target outside the
    swept range) are dropped and counted. The paired test is ``efe_picbreeder.stats.paired_comparison``
    with ``higher_is_better=False`` on the surviving seeds.
    """
    if target_lifts is None:
        target_lifts = matched_lift_targets(
            points_a_by_seed, points_b_by_seed, metric=metric, n_targets=n_targets, lift_key=lift_key
        )
    seeds = sorted((s for s in points_a_by_seed if s in points_b_by_seed), key=lambda x: str(x))
    rows: list[dict[str, Any]] = []
    for t in target_lifts:
        va: list[float] = []
        vb: list[float] = []
        used: list[Any] = []
        for s in seeds:
            a = interpolate_at_lift(points_a_by_seed[s], t, metric=metric, lift_key=lift_key)
            b = interpolate_at_lift(points_b_by_seed[s], t, metric=metric, lift_key=lift_key)
            if math.isfinite(a) and math.isfinite(b):
                va.append(a)
                vb.append(b)
                used.append(s)
        row: dict[str, Any] = {
            "target_lift": float(t),
            "seeds_used": [str(s) for s in used],
            "n_dropped": int(len(seeds) - len(used)),
            "per_seed_a": va,
            "per_seed_b": vb,
        }
        if va:
            row["paired"] = paired_comparison(va, vb, higher_is_better=False)
        rows.append(row)
    return {"metric": str(metric), "lift_key": str(lift_key), "n_seeds": len(seeds), "targets": rows}


# ---------------------------------------------------------------------------
# 3. Validation-based selection for every trained arm
# ---------------------------------------------------------------------------


class ValidationEarlyStopper:
    r"""Best-validation-step selection with one cadence and patience for every arm.

    ``val_fn()`` returns a held-out score (higher is better, e.g. the mean log-prob lift over the frozen base
    on a ``val`` split; never a test split). The score is measured before training (update 0, which means
    "do not train"), every ``every`` optimizer updates, and after the last update. Training stops after
    ``patience`` consecutive non-improving evaluations (``patience=None`` trains the full budget). ``finish``
    restores the parameters of the best evaluation and returns the selected update count.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        val_fn: Callable[[], float],
        *,
        every: int = VAL_STOP_EVERY_DEFAULT,
        patience: int | None = VAL_STOP_PATIENCE_DEFAULT,
        budget: int | None = None,
        buffers: Iterable[torch.Tensor] = (),
    ) -> None:
        self.params = [p for p in params]
        self.buffers = [b for b in buffers]
        self.val_fn = val_fn
        self.every = max(1, int(every))
        self.patience = None if patience is None else max(1, int(patience))
        self.budget = None if budget is None else int(budget)
        self.best_score = -math.inf
        self.best_step = 0
        self.best_state: list[torch.Tensor] | None = None
        self.bad = 0
        self.evals: list[tuple[int, float]] = []
        self.last_checked_step = -1
        self.stopped_early = False

    def _snapshot(self) -> list[torch.Tensor]:
        return [t.detach().clone() for t in (*self.params, *self.buffers)]

    @torch.no_grad()
    def check(self, step: int) -> bool:
        """Evaluate after ``step`` updates; returns True when training should stop."""
        if int(step) == self.last_checked_step:
            return False
        self.last_checked_step = int(step)
        v = float(self.val_fn())
        score = v if math.isfinite(v) else -math.inf
        self.evals.append((int(step), score))
        if self.best_state is None or score > self.best_score + 1e-12:
            self.best_score, self.best_step, self.best_state = score, int(step), self._snapshot()
            self.bad = 0
        else:
            self.bad += 1
        if self.patience is not None and self.bad >= self.patience:
            self.stopped_early = True
            return True
        return False

    def start(self) -> None:
        """Measure the untrained adapter (update 0)."""
        self.check(0)

    def after_update(self, n_updates: int) -> bool:
        """Call after each optimizer update; evaluates on the cadence and returns True to stop."""
        if int(n_updates) % self.every == 0:
            return self.check(int(n_updates))
        return False

    @torch.no_grad()
    def finish(self, n_updates: int) -> dict[str, Any]:
        """Final evaluation, restore the best parameters, and return the selection record."""
        self.check(int(n_updates))
        if self.best_state is not None:
            for t, s in zip((*self.params, *self.buffers), self.best_state):
                t.copy_(s.to(device=t.device, dtype=t.dtype))
        return {
            "enabled": True,
            "selected_step": int(self.best_step),
            "updates_run": int(n_updates),
            "budget": self.budget,
            "every": int(self.every),
            "patience": self.patience,
            "best_val_score": float(self.best_score) if math.isfinite(self.best_score) else None,
            "stopped_early": bool(self.stopped_early),
            "val_evals": [[int(s), (float(v) if math.isfinite(v) else None)] for s, v in self.evals],
        }

    @staticmethod
    def disabled_record(reason: str) -> dict[str, Any]:
        return {"enabled": False, "reason": str(reason)}


# ---------------------------------------------------------------------------
# 4. Leakage audit beyond hashes
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
# Coined entities in the P3 generators are capitalized hyphenated compounds such as "Kepler-Vexis".
COINED_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Z0-9][A-Za-z0-9]*)+\b")


def _first_words(text: str, k: int) -> tuple[str, ...] | None:
    w = [t.lower() for t in _WORD_RE.findall(text)]
    return tuple(w[:k]) if len(w) >= k else None


def _entities(text: str, pattern: re.Pattern[str]) -> set[str]:
    return set(pattern.findall(text))


def _get(item: Any, field: str) -> str:
    return str(item[field] if isinstance(item, Mapping) else getattr(item, field))


def audit_leakage_beyond_hashes(
    train_items: Sequence[Any],
    test_items: Sequence[Any],
    *,
    entity_pattern: re.Pattern[str] = COINED_ENTITY_RE,
) -> dict[str, Any]:
    r"""Near-duplicate diagnostics between one task's train and test items (report only).

    Items need ``prompt`` and ``continuation`` (attributes or keys). Reports the fraction of test
    continuations whose first one and first two words equal those of some train continuation, the fraction
    of test prompts containing a coined entity that also appears in a train prompt or continuation, and the
    effective $n$: the number of unique test continuations (whitespace and case normalized).
    """
    n_test = len(test_items)
    train_first1 = {f for it in train_items if (f := _first_words(_get(it, "continuation"), 1)) is not None}
    train_first2 = {f for it in train_items if (f := _first_words(_get(it, "continuation"), 2)) is not None}
    train_entities: set[str] = set()
    for it in train_items:
        train_entities |= _entities(_get(it, "prompt"), entity_pattern) | _entities(_get(it, "continuation"), entity_pattern)
    share1 = share2 = ent_hits = 0
    shared_entities: set[str] = set()
    for it in test_items:
        c = _get(it, "continuation")
        f1, f2 = _first_words(c, 1), _first_words(c, 2)
        share1 += int(f1 is not None and f1 in train_first1)
        share2 += int(f2 is not None and f2 in train_first2)
        hit = _entities(_get(it, "prompt"), entity_pattern) & train_entities
        ent_hits += int(bool(hit))
        shared_entities |= hit
    uniq = {" ".join(_get(it, "continuation").lower().split()) for it in test_items}
    den = float(max(1, n_test))
    return {
        "n_train": len(train_items),
        "n_test": n_test,
        "test_cont_first1_shared_frac": share1 / den,
        "test_cont_first2_shared_frac": share2 / den,
        "test_prompt_coined_entity_reuse_frac": ent_hits / den,
        "shared_coined_entities": sorted(shared_entities),
        "unique_test_continuations": len(uniq),
        "effective_n_frac": len(uniq) / den,
    }


def audit_suite_leakage_beyond_hashes(
    suite_a: Any | None = None,
    suite_b1: Any | None = None,
    suite_b2: Any | None = None,
) -> dict[str, Any]:
    """Run ``audit_leakage_beyond_hashes`` per task of Suite A (per skill), B1 and B2. Report only."""
    out: dict[str, Any] = {"note": "report only; splits unchanged"}
    if suite_a is not None:
        per_skill: dict[str, Any] = {}
        for sname in suite_a.skill_names:
            train = list(suite_a.evo_v0[sname]) + list(suite_a.evo_v1[sname])
            test = list(suite_a.test_std[sname]) + list(suite_a.test_para[sname])
            per_skill[sname] = audit_leakage_beyond_hashes(train, test)
        out["suite_a"] = per_skill
    if suite_b1 is not None:
        out["suite_b1"] = {
            t.task_id: audit_leakage_beyond_hashes(t.train, t.test)
            for t in (suite_b1.compatible_task, suite_b1.incompatible_task)
        }
    if suite_b2 is not None:
        out["suite_b2"] = {t.task_id: audit_leakage_beyond_hashes(t.train, t.test) for t in suite_b2.tasks}
    return out


# ---------------------------------------------------------------------------
# 5. Dataset seed
# ---------------------------------------------------------------------------


def resolve_suite_a_dataset_seed(run_seed: int, *, follow_run_seed: bool, default: int = DEFAULT_SUITE_A_DATASET_SEED) -> int:
    """Suite A dataset seed: the run seed when ``follow_run_seed``, else the historical fixed ``default`` (42)."""
    return int(run_seed) if follow_run_seed else int(default)

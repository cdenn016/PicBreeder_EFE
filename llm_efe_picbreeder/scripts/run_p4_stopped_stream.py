r"""Experiment 11 of ``docs/hypotheses_2026-12-21_protocols.md``: does an edit stopped on validation data need confinement?

The six tasks of Suite C1 are learned in order behind the registered router by a span of 64 recruited atoms, an
unconfined edit of rank 4 and a LoRA of rank 4. Every module is trained for the registered number of steps, with the
functions, seeds and minibatches of ``run_p4_equal_gain.py``, and its lift on the validation prompts is measured after
every step with the gate held open. Up to three modules of a run are kept:

``fixed``     the one after the last step.
``stopped``   the one with the highest validation lift, the earlier step if two are equal.
``patience``  the best one at the time when three steps in a row have brought no new best (described only).

The six modules of one kind form a stream, which is evaluated behind the router after the sixth task. Eight splits of
the cases, of which 42 is the registered one. A unit is one training run (``t<nn>_<arm>.json`` and ``.pt``) or one
stream (``stream_<kind>_<arm>.json``) under ``units/seed_<split>``.

After split 42 the KL of the fixed streams is compared with the stored values (check 1), and the campaign stops if one
is missed; ``--go-on`` overrides.

``--analyze`` reads both models; while units are absent it prints the checks and no outcome.
For edits $a$ and $b$ the value of a split is the mean over the models of
$\ln K_a - \ln K_b$, where $K$ is the KL on the 128 T0 prompts after the sixth task. Primary outcome: stopped
unconfined over stopped span, exact two-sided sign-flip test over the splits and 95% t interval. Supported if the
upper limit lies below 1 and the lift on the test prompts is not lower by more than 0.1 nats, refuted if the lower
limit lies above 1. The design is fixed in the constants below and not read from the configuration.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

if __name__ == "__main__":  # before NumPy and PyTorch are imported
    _n = re.search(r"--num-threads[= ](\d+)", " ".join(sys.argv))
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(min(8, int(_n.group(1)) if _n else 6))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p4_equal_gain as eg  # noqa: E402  (puts the src folders of this checkout first in sys.path)

import torch  # noqa: E402

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset, compute_kl_divergence  # noqa: E402
from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner  # noqa: E402
from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402
from llm_efe_picbreeder.plasticity.baselines_p4 import RoutedPerTaskTailLoRA  # noqa: E402
from llm_efe_picbreeder.plasticity.trigger_routing import BaseTriggerGate, RoutingOutput  # noqa: E402

EXPERIMENT = "p4_stopped_stream"
UNIT_SCHEMA = 1

# The design of the protocol.
MODELS = ("gemma3_1b", "gemma2_2b")
CHECK_SPLIT = 42  # the registered split: its fixed edits must return the stored values, and it enters no comparison
SPLITS = (256, 512, 1024, 2027, 3141, 4243, 5501, 6067)  # none of them was used by the equal-gain experiment
SPAN, FREE, LORA = ARM_NAMES = ("span64", "free_r4", "routed_lora_r4")
KINDS = ("fixed", "stopped", "patience")
N_TASKS = 6
PATIENCE = 3  # steps in a row without a new best
SETTINGS = {
    "equal_gain": {"registered_split_seed": CHECK_SPLIT, "span_atoms": 64, "rank": 4},
    "experiment": {"cpu_bf16": True, "use_wikitext": True},
}
REGISTERED_KL = {  # KL on T0 after T6 at the registered split, read in bf16
    "gemma3_1b": {SPAN: 0.1864, FREE: 0.9095, LORA: 0.1262},
    "gemma2_2b": {SPAN: 0.1289, FREE: 0.7484, LORA: 0.2943},
}
REPRODUCTION_TOLERANCE = 0.01
LIFT_TOLERANCE = 0.1  # nats
MAX_CLOSED_PAIRS = 4  # of the sixteen pairs of model and split
NO_PROTECTION = 1.5
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/{EXPERIMENT}_{m}.yaml" for m in MODELS]


@dataclass(frozen=True)
class Unit:
    seed: int  # the split
    arm: str
    step: int  # 1-based position of the task; 0 for a stream
    kind: str  # "train" or one of KINDS

    @property
    def stem(self) -> str:
        return f"units/seed_{self.seed}/" + (f"t{self.step:02d}_{self.arm}" if self.kind == "train" else f"stream_{self.kind}_{self.arm}")


def plan_units(arms: Sequence[str], splits: Sequence[int]) -> list[Unit]:
    """All units in the order in which they run: split, then task and arm, then arm and kind. The registered split has fixed streams only."""
    units: list[Unit] = []
    for s in splits:
        units += [Unit(int(s), a, step, "train") for step in range(1, N_TASKS + 1) for a in arms]
        units += [Unit(int(s), a, 0, k) for a in arms for k in (KINDS[:1] if s == CHECK_SPLIT else KINDS)]
    return units


def departures(cfg: dict[str, Any]) -> list[str]:
    """Settings that differ from the registered run or from the constants of this file."""
    return eg.differences_from_registered(cfg) + [f"{b}.{k}" for b, want in SETTINGS.items() for k, v in want.items() if cfg[b].get(k) != v]


def chosen_steps(lifts: Sequence[float]) -> dict[str, int]:
    """1-based step of each kind of module, from the validation lift after every step."""
    if not all(math.isfinite(x) for x in lifts):
        raise ValueError(f"a validation lift is not finite: {list(lifts)}")
    best, patience = 1, None
    for step, x in enumerate(lifts, start=1):
        if x > lifts[best - 1]:
            best = step
        elif patience is None and step - best >= PATIENCE:
            patience = best
    return {"fixed": len(lifts), "stopped": best, "patience": best if patience is None else patience}


def validation_overlap(task: Any) -> int:
    """Validation cases that occur among the training or test cases. A case has one continuation, which no other case shares."""
    return len({it.continuation for it in task.val} & {it.continuation for it in task.train + task.test})


# ---------------------------------------------------------------------------
# Routing of single tasks and evaluation on T0
# ---------------------------------------------------------------------------


class OnlyTaskGate(BaseTriggerGate):
    """Decision of ``router`` over all of its keys, after which the tokens that went to another task are left closed."""

    router_family: str = "only_task"

    def __init__(self, router: BaseTriggerGate, task_slot: int) -> None:
        super().__init__(router.d_model)
        self.router, self.task_slot = router, int(task_slot)

    @property
    def num_tasks(self) -> int:
        return self.router.num_tasks

    @torch.no_grad()
    def route(self, h_at_hook: torch.Tensor, *, top1_only: bool = True) -> RoutingOutput:
        out = self.router.route(h_at_hook, top1_only=top1_only)
        mine = out.active_mask & (out.best_task_idx == self.task_slot)  # (B, S)
        return dataclasses.replace(
            out,
            gate_weights=out.gate_weights * mine.unsqueeze(-1),
            active_mask=mine,
            best_task_idx=torch.where(mine, out.best_task_idx, -1),
            best_task_gate=out.best_task_gate * mine.unsqueeze(-1),
        )


@contextmanager
def only_task(graft: Any, slot: int) -> Iterator[Any]:
    """The graft with no module but that of ``slot`` allowed to act."""
    router = graft.router
    graft.router = OnlyTaskGate(router, slot)
    try:
        yield graft
    finally:
        graft.router = router


class StreamBench(eg.Bench):
    """The bench of the equal-gain runner whose T0 prompts are the 128 of the registered evaluation."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.t0_snapshot = self.routed_splits[0]["t0_test"]  # also what the float32 tail is given

    def t0_kl_float32(self, graft: Any) -> float:
        """KL on T0 behind the graft's router with the tail in float32; the graft must be detached."""
        r32, se32, pack32 = self._float32
        lora = isinstance(graft, RoutedPerTaskTailLoRA)
        if lora:
            graft._runner = [r32]
        try:
            with eg.attached(graft):
                return self._t0_kl(se32, pack32, graft)[0]
        finally:
            if lora:
                graft._runner = [self.runner]


def t0_change(bench: StreamBench, graft: Any) -> dict[str, Any]:
    r"""$\mathrm{KL}(p_{\mathrm{base}} \Vert p_{\mathrm{edit}})$ on T0 with the tail in float32, and in bf16 as ``run_six_task_continual_arm`` reads it.

    Every comparison uses the float32 value: the rounding of bf16 adds about 0.001 nats, which counts for small changes only.
    """
    pack = bench.t0_snapshot
    with eg.attached(graft):
        m, lg = core.eval_continuation_split(bench.safe_eval, pack, single_mod=graft, tag="t0", return_logits=True)
    kl = float(compute_kl_divergence(bench.routed_splits[2]["t0_logits"], lg, pack["pv"])["mean_kl"])
    return {"kl_t0": bench.t0_kl_float32(graft), "kl_t0_bf16": kl, "t0_top1": float(m["top1_acc"])}


@torch.no_grad()
def open_tokens(router: BaseTriggerGate, pack: dict[str, Any]) -> dict[str, Any]:
    """Where the router opens. A token acts if a scored position follows it or coincides with it."""
    c = pack["cache"]
    task = torch.cat([router.route(h).best_task_idx for h in c.hidden_at_hook.split(64)])  # (B, S), -1 where closed
    task = torch.where(c.content_mask, task, -1)
    last = pack["pp"].masked_fill(~pack["pv"], -1).max(dim=1).values  # (B,)
    acting = (task >= 0) & (torch.arange(task.shape[1]) <= last.unsqueeze(1))
    return {
        "content_tokens": int(c.content_mask.sum()),
        "open_tokens": int((task >= 0).sum()),
        "acting_tokens": int(acting.sum()),
        "acting_by_task": torch.bincount(task[acting], minlength=N_TASKS).tolist(),
        "sha256": hashlib.sha256(task.numpy().tobytes()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def unit_header(cfg: dict[str, Any], u: Unit) -> dict[str, Any]:
    """Identity of a unit and the hash of every setting that determines its result."""
    settings = {
        "schema": UNIT_SCHEMA,
        "unit": dataclasses.asdict(u),
        "arm": eg.arm_settings(u.arm),
        "patience": PATIENCE,
        "precision": bool(cfg["experiment"]["cpu_bf16"]),
        "use_wikitext": bool(cfg["experiment"]["use_wikitext"]),
        **{k: cfg[k] for k in ("model", "routing", "suite_c1", "controls", "equal_gain")},
        **{k: cfg[k] for k in ("evaluation",) if k in cfg},  # absent from the stored units' settings
    }
    return {"unit": dataclasses.asdict(u), "fingerprint": eg.config_hash(settings)}


def unit_status(cfg: dict[str, Any], u: Unit, out_dir: Path) -> str:
    """``"missing"``, ``"stale"`` (made under other settings) or ``"current"``."""
    path = out_dir / f"{u.stem}.json"
    if not path.exists() or (u.kind == "train" and not path.with_suffix(".pt").exists()):
        return "missing"
    return "current" if (core._read_json_or_none(path) or {}).get("fingerprint") == unit_header(cfg, u)["fingerprint"] else "stale"


def provenance(cfg: dict[str, Any], **extra: Any) -> dict[str, Any]:
    config = {"experiment": EXPERIMENT, "model_id": cfg["model"]["model_id"], "cfg": cfg, **extra}
    return eg.build_provenance(config, repo_root=eg.REPO_ROOT)


def check_output(cfg: dict[str, Any], units: Sequence[Unit], out_dir: Path, *, resume: bool) -> None:
    """Refuse a foreign folder, units made under other settings and, without ``resume``, any finished unit."""
    if not out_dir.exists() or not any(out_dir.iterdir()):
        return
    stored = (eg.read_provenance(out_dir) or {}).get("config") or {}
    if (stored.get("experiment"), stored.get("model_id")) != (EXPERIMENT, cfg["model"]["model_id"]):
        raise SystemExit(f"refusing to write into {out_dir}: it holds results of something else")
    stale = [u.stem for u in units if unit_status(cfg, u, out_dir) == "stale"]
    if stale:
        raise SystemExit(f"{out_dir} holds {len(stale)} units made under other settings, e.g. {stale[0]}; use another output_root")
    eg.check_no_overwrite(cfg, units, out_dir, resume=resume)


def _load_state(mod: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in mod.named_parameters():
            p.copy_(state[name])


def restore_module(bench: eg.Bench, u: Unit, graft: Any, out_dir: Path, kind: str) -> int:
    """Append the kept module ``kind`` of the finished training unit ``u`` to its graft; returns its step."""
    saved = torch.load(out_dir / f"{u.stem}.pt", map_location="cpu", weights_only=True)
    step = int(saved["steps"][kind])
    _load_state(bench.add_module(eg.ARMS[u.arm], graft, saved["write_basis"], int(saved["module_seed"])), saved["snapshots"][step])
    return step


def train_unit(
    bench: eg.Bench, u: Unit, graft: Any, packs: dict[str, dict[str, Any]], *, lr_factor: float = 1.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one module as ``run_p4_equal_gain._run_train_unit`` does; returns the measurements and the kept modules.

    ``lr_factor`` multiplies the arm's registered rate (experiment E4); ``u`` needs ``arm``, ``seed`` and ``step`` only.
    """
    cfg, arm, slot = bench.cfg, eg.ARMS[u.arm], u.step - 1
    s_cfg = cfg["suite_c1"]
    m_seed = eg.module_seed(cfg, arm, "c1", u.seed, u.step)
    basis = bench.write_basis(arm, "c1", packs["train"])
    mod = bench.add_module(arm, graft, basis, m_seed)
    read_init = hashlib.sha256(mod.V.detach().numpy().tobytes()).hexdigest() if hasattr(mod, "V") else None
    states: dict[int, dict[str, torch.Tensor]] = {}
    lifts: list[float] = []

    def _lift(pack: str) -> float:
        with eg.held_open(graft, slot) as held:
            return float(core.eval_continuation_split(bench.safe_eval, packs[pack], single_mod=held, tag=pack)[0]["mean_logprob_lift"])

    def _after_step(step: int, _losses: list[float]) -> None:
        lifts.append(_lift("val"))
        states[step] = {n: p.detach().clone() for n, p in mod.named_parameters()}
        for old in set(states) - set(chosen_steps(lifts).values()):
            del states[old]

    n = int(s_cfg["steps_per_task"])
    losses = eg.train_with_snapshots(
        bench.runner,
        graft,
        slot,
        packs["train"],
        steps=n,
        batch_size=int(s_cfg["batch_size"]),
        lr=eg.learning_rate(cfg, arm, "c1") * lr_factor,
        seed=u.seed * 100 + u.step * 17,
        snapshot_steps=range(1, n + 1),
        on_snapshot=_after_step,
    )
    test: dict[int, float] = {}
    for step in sorted(states):  # the last step comes last, so that the graft keeps the fixed module
        _load_state(mod, states[step])
        test[step] = _lift("test")
    steps = chosen_steps(lifts)
    result = {"module_seed": m_seed, "read_init_sha256": read_init, "losses": losses, "lift_val": lifts, "steps": steps, "lift_test": test}
    return result, {"module_seed": m_seed, "write_basis": basis, "steps": steps, "snapshots": states}


def stream_unit(
    bench: StreamBench,
    u: Unit,
    pack: Callable[[int, str], dict[str, Any]],
    out_dir: Path,
    *,
    source: Callable[[int], Any] | None = None,
    kind: str | None = None,
) -> dict[str, Any]:
    """The six kept modules of one kind behind a router that grew task by task, evaluated after the sixth task.

    The averages over T0 to T5 need the outputs on the test prompts of T1 to T5 right after their own task, as in
    ``run_six_task_continual_arm``; these are the only evaluations before the end. All prompts are cached first,
    because a resumed campaign may not have cached them yet and their base logits must not pass through an attached
    LoRA. ``source(i)`` names the training unit whose module of kind ``kind`` is task ``i``'s; by default the unit
    of ``u``'s split and arm, and ``u.kind``.
    """
    for i in range(1, N_TASKS + 1):
        pack(i, "train")
        pack(i, "test")
    core._reset_safe_eval(bench.safe_eval)
    router = bench.new_router()
    graft = bench.new_graft(eg.ARMS[u.arm], "c1", router)

    def _test(i: int) -> tuple[dict[str, float], torch.Tensor]:
        return core.eval_continuation_split(bench.safe_eval, pack(i, "test"), single_mod=graft, tag=f"t{i}", return_logits=True)

    own: dict[int, torch.Tensor] = {}
    steps: list[int] = []
    with eg.attached(graft):
        for i in range(1, N_TASKS + 1):
            router.register_task(core._gather_pred_h(pack(i, "train"), bench.layer), bench.bg)
            trained = Unit(u.seed, u.arm, i, "train") if source is None else source(i)
            steps.append(restore_module(bench, trained, graft, out_dir, kind or u.kind))
            if i < N_TASKS:
                own[i] = _test(i)[1]
        rows = {i: _test(i) for i in range(1, N_TASKS + 1)}
        wiki = core.eval_off_topic_kl(bench.safe_eval, bench.routed_splits[0]["off_test_wiki"], single_mod=graft, force_consensus=True, tag="wiki")
    since = [float(compute_kl_divergence(own[i], rows[i][1], pack(i, "test")["pv"])["mean_kl"]) for i in own]
    opened = {"t0": open_tokens(router, bench.t0_snapshot), **{f"t{i}": open_tokens(router, pack(i, "test")) for i in rows}}
    t0 = t0_change(bench, graft)
    by_task = []
    for slot, n_acting in enumerate(opened["t0"]["acting_by_task"]):
        with only_task(graft, slot):
            by_task.append(bench.t0_kl_float32(graft) if n_acting else 0.0)
    lift = [float(m["mean_logprob_lift"]) for m, _ in rows.values()]
    final = {
        **t0,
        "kl_t0_by_task": by_task,
        "kl_t1_to_t5": since,
        "kl_t0_t5": (t0["kl_t0_bf16"] + sum(since)) / N_TASKS,  # bf16 throughout, as the stored values of O-LoRA
        "top1": [float(m["top1_acc"]) for m, _ in rows.values()],
        "lift": lift,
        "mean_lift": sum(lift) / N_TASKS,
        "wiki_kl": float(wiki["mean_kl"]),
        "wiki_ppl_ratio": float(wiki["ppl_ratio"]),
    }
    return {"steps": steps, "same_as": None, "router": opened, "final": final}


# ---------------------------------------------------------------------------
# The campaign
# ---------------------------------------------------------------------------


def run_split(
    bench: StreamBench, tasks: Sequence[Any], units: Sequence[Unit], current: set[Unit], out_dir: Path, store: Callable[[Unit, dict[str, Any]], None]
) -> None:
    """All missing units of one split. Its grafts and prompt packs live in this function only."""
    packs: dict[tuple[int, str], dict[str, Any]] = {}

    def _pack(step: int, part: str) -> dict[str, Any]:
        if (step, part) not in packs:
            packs[step, part] = bench.prompt_pack(getattr(tasks[step - 1], part), "c1", base_tail=part != "train", tag=f"c1_t{step}_{part}")
        return packs[step, part]

    train = [u for u in units if u.kind == "train"]
    last = max((u.step for u in train if u not in current), default=0)
    if last:
        router = bench.new_router()
        grafts = {a: bench.new_graft(eg.ARMS[a], "c1", router) for a in dict.fromkeys(u.arm for u in train)}
    for step in range(1, last + 1):
        router.register_task(core._gather_pred_h(_pack(step, "train"), bench.layer), bench.bg)
        for u in (u for u in train if u.step == step):
            with eg.attached(grafts[u.arm]) as graft:
                if u in current:
                    restore_module(bench, u, graft, out_dir, "fixed")
                    continue
                core._reset_safe_eval(bench.safe_eval)
                result, module = train_unit(bench, u, graft, {p: _pack(step, p) for p in ("train", "val", "test")})
            (out_dir / u.stem).parent.mkdir(parents=True, exist_ok=True)
            eg._save_module(out_dir / f"{u.stem}.pt", module)
            store(u, {**result, "validation_overlap": validation_overlap(tasks[step - 1])})
        packs.pop((step, "val"), None)

    for u in (u for u in units if u.kind != "train" and u not in current):
        chosen = [core._read_json_or_none(out_dir / f"{Unit(u.seed, u.arm, i, 'train').stem}.json")["steps"] for i in range(1, N_TASKS + 1)]
        same = next((k for k in KINDS[: KINDS.index(u.kind)] if all(c[k] == c[u.kind] for c in chosen)), None)
        twin = core._read_json_or_none(out_dir / f"{Unit(u.seed, u.arm, 0, same).stem}.json") if same else None
        if twin:  # the same six modules were evaluated as another kind
            store(u, {**{k: twin[k] for k in ("steps", "router", "final")}, "same_as": same})
        else:
            store(u, stream_unit(bench, u, _pack, out_dir))


def reproduces(got: float | None, stored: float) -> bool:
    """Whether a fixed edit at the registered split returns the stored KL on T0 (check 1)."""
    return got is not None and abs(got / stored - 1.0) <= REPRODUCTION_TOLERANCE


def compare_with_registered(registered: Mapping[str, float], out_dir: Path, *, go_on: bool) -> None:
    """Print check 1 for the fixed streams of the registered split; stop if one of them misses its stored KL, unless ``go_on``."""
    missed = []
    for arm, want in registered.items():
        row = core._read_json_or_none(out_dir / f"{Unit(CHECK_SPLIT, arm, 0, 'fixed').stem}.json")
        if row is None:  # the campaign leaves this arm out
            continue
        got = float(row["final"]["kl_t0_bf16"])
        ok = reproduces(got, want)
        missed += [] if ok else [arm]
        print(f"[{EXPERIMENT}] check 1, {arm}: {'pass' if ok else 'FAIL'} (stored {want:.4f}, now {got:.4f})", flush=True)
    if missed and not go_on:
        raise SystemExit(f"the fixed edits of split {CHECK_SPLIT} do not return the stored KL within {REPRODUCTION_TOLERANCE:.0%}: {', '.join(missed)}; "
                         "stopped before the other splits. With --resume --go-on the campaign continues, and the verdict then names the check.")


def run_campaign(
    bench: StreamBench, streams: dict[int, eg.Streams], units: Sequence[Unit], out_dir: Path, *, registered: Mapping[str, float] | None = None, go_on: bool = False
) -> None:
    """Compute every unit that is not on disk, one file per unit, written atomically. ``registered``: stored KL per arm for check 1."""
    cfg = bench.cfg
    code = {"git_commit": eg.git_commit(eg.REPO_ROOT), "code_diff_sha256": eg.code_diff_sha256(eg.REPO_ROOT), "num_threads": torch.get_num_threads()}
    current = {u for u in units if unit_status(cfg, u, out_dir) == "current"}
    trained = lambda u: all(Unit(u.seed, u.arm, i, "train") in current for i in range(1, N_TASKS + 1))  # noqa: E731
    current = {u for u in current if u.kind == "train" or trained(u)}  # a stream follows its training runs
    print(f"[{EXPERIMENT}] {len(units)} units, {len(current)} on disk, {len(units) - len(current)} to compute", flush=True)
    t_unit, n_done = time.perf_counter(), len(current)

    def _store(u: Unit, result: dict[str, Any]) -> None:
        nonlocal t_unit, n_done
        now = time.perf_counter()
        payload = {**unit_header(cfg, u), "code": code, **result, "guard": bench.safe_eval.snapshot_stats(), "wall_time_s": now - t_unit}
        core.atomic_write_json(out_dir / f"{u.stem}.json", payload)
        n_done += 1
        print(f"[{EXPERIMENT}] {n_done}/{len(units)} {u.stem} ({now - t_unit:.1f} s)", flush=True)
        t_unit = now

    for seed in dict.fromkeys(u.seed for u in units):
        run_split(bench, streams[seed].tasks("c1"), [u for u in units if u.seed == seed], current, out_dir, _store)
        gc.collect()  # anything of the split that is part of a reference cycle
        if seed == CHECK_SPLIT and registered:
            compare_with_registered(registered, out_dir, go_on=go_on)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

Edit = tuple[str, str]  # arm, kind
PRIMARY: tuple[Edit, Edit] = ((FREE, "stopped"), (SPAN, "stopped"))
SECOND_FAMILY: dict[str, tuple[Edit, Edit, float]] = {
    f"1) fixed over stopped, {FREE}": ((FREE, "fixed"), (FREE, "stopped"), 2.0),
    f"2) fixed over stopped, {LORA}": ((LORA, "fixed"), (LORA, "stopped"), 2.0),
    f"3) stopped {LORA} over stopped {SPAN}": ((LORA, "stopped"), (SPAN, "stopped"), 1.0),
    f"4) stopped {FREE} over fixed {SPAN}": ((FREE, "stopped"), (SPAN, "fixed"), 1.0),
}


def decide(ci95: Sequence[float] | None, lifts: Sequence[float], n_closed: int) -> str:
    """Decision rule for the primary ratio. ``lifts``, unconfined minus span, qualify the support: a lower change with less gain is none."""
    if n_closed > MAX_CLOSED_PAIRS:
        return "no verdict"
    if ci95 is None or not lifts:
        return "undecided"
    if ci95[1] < 1.0:
        return "supported" if min(lifts) >= -LIFT_TOLERANCE else "undecided"
    return "refuted" if ci95[0] > 1.0 else "undecided"


def unmet(ci95: Sequence[float] | None, lifts: Sequence[float], verdict: str) -> dict[str, list[str]]:
    """For either sentence that the protocol makes conditional, the conditions that are not met."""
    if ci95 is None or not lifts:
        return {"confinement brings no protection": ["no interval"], "confinement protects": ["no interval"]}
    return {
        "confinement brings no protection": [
            *(["the verdict is not undecided"] if verdict != "undecided" else []),
            *([f"the upper 95% limit is not below {NO_PROTECTION:g}"] if ci95[1] >= NO_PROTECTION else []),
            *([f"the unconfined edit gains less by {-min(lifts):.3f} nats"] if min(lifts) < -LIFT_TOLERANCE else []),
        ],
        "confinement protects": [
            *(["the claim is not refuted"] if verdict != "refuted" else []),
            *([f"the span gains less by {max(lifts):.3f} nats"] if max(lifts) > LIFT_TOLERANCE else []),
        ],
    }


def carrying_lift_difference(x: Mapping[str, Any], y: Mapping[str, Any]) -> float:
    r"""$\sum_t w_t (\ell^x_t - \ell^y_t)$ with $w_t$ the share of task $t$ in the change on T0, averaged over the two edits.

    The mean lift can hide that an edit learned little on the one or two tasks that carry the change.
    """
    a, b = sum(x["kl_t0_by_task"]), sum(y["kl_t0_by_task"])
    w = [0.5 * (p / a + q / b) for p, q in zip(x["kl_t0_by_task"], y["kl_t0_by_task"])]
    return sum(v * (p - q) for v, p, q in zip(w, x["lift"], y["lift"]))


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def analyze(cfgs: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    """Checks, primary outcome, verdict, second family and description, printed and written to ``out``; the checks only while units are absent."""
    import analyze_p4_equal_gain as ana

    models = [str(c["experiment"]["name"]).replace(f"{EXPERIMENT}_", "") for c in cfgs]
    rows: dict[tuple[str, Unit], dict[str, Any]] = {}
    absent: list[str] = []
    for m, cfg in zip(models, cfgs):
        root = core._resolve_repo_path(cfg["experiment"]["output_root"])
        for u in plan_units(ARM_NAMES, (CHECK_SPLIT, *SPLITS)):
            row = core._read_json_or_none(root / f"{u.stem}.json")
            if row is None or row.get("fingerprint") != unit_header(cfg, u)["fingerprint"]:
                absent.append(f"{m}/{u.stem} ({'missing' if row is None else 'made under other settings'})")
            else:
                rows[m, u] = row
    lines: list[str] = []
    faults: dict[str, list[str]] = {}  # what failed, under the arm that it concerns or under "all"
    checks: dict[str, Any] = {}

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    def fault(key: str, text: str) -> None:
        faults.setdefault(key, []).append(text)

    def flag(*edits: Edit) -> str:
        return ana._flag([f for k in ("all", *dict.fromkeys(a for a, _ in edits)) for f in faults.get(k, [])])

    # ----- checks, before any outcome -----
    say("## Checks")
    states = sorted({(r["code"]["git_commit"][:8], (r["code"]["code_diff_sha256"] or "clean")[:8]) for r in rows.values() if "code" in r})
    changed = {m: departures(c) for m, c in zip(models, cfgs) if departures(c)}
    both = sorted(models) == sorted(MODELS)
    checks["complete"] = {"ok": not absent and both and not changed, "units": len(rows), "absent": len(absent), "models": models, "departures": changed, "code_states": states}
    say(f"Check 0, design as registered and complete: {ana._mark(checks['complete']['ok'])} ({len(rows)} units of {', '.join(models)}, {len(absent)} absent; code states {states or 'not recorded'})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if absent:
        fault("all", f"campaign not complete, {len(absent)} units absent")
    if not both:
        fault("all", "the protocol asks for both models")
    for m, keys in changed.items():
        fault("all", f"settings of {m} depart from the protocol: {', '.join(keys)}")
    # A comparison that was not made does not pass: every check below counts what it has seen.
    reads: dict[tuple[str, int, int], list[str]] = {}
    for (m, u), r in rows.items():
        if u.kind == "train" and u.arm in (SPAN, FREE) and u.seed != CHECK_SPLIT:
            reads.setdefault((m, u.seed, u.step), []).append(str(r["read_init_sha256"]))
    n_reads, n_pairs, unequal = sum(len(v) == 2 for v in reads.values()), len(models) * len(SPLITS) * N_TASKS, sum(len(set(v)) > 1 for v in reads.values())
    checks["shared_read"] = {"ok": n_reads == n_pairs and not unequal, "tasks": n_reads, "expected": n_pairs, "different": unequal}
    say(f"Check 0b, span and unconfined edit start from one read matrix at every split but {CHECK_SPLIT}: {ana._mark(checks['shared_read']['ok'])} ({n_reads} of {n_pairs} tasks compared, {unequal} different)")
    if unequal:
        fault("all", "read matrices differ")

    checks["reproduction"] = []
    for m in (m for m in models if m in REGISTERED_KL):
        for arm, want in REGISTERED_KL[m].items():
            row = rows.get((m, Unit(CHECK_SPLIT, arm, 0, "fixed")))
            got = row["final"]["kl_t0_bf16"] if row else None
            ok = reproduces(got, want)
            checks["reproduction"].append({"model": m, "arm": arm, "stored": want, "measured": got, "ok": ok})
            say(f"Check 1, T0 KL after T6 of the fixed edit returns the stored value within 1%, {m} {arm}: {ana._mark(ok)} (stored {want:.4f}, now {'none' if got is None else format(got, '.4f')})")
            if not ok:
                fault(arm, f"reproduction of {arm} on {m}")

    routers: dict[tuple[str, int], list[str]] = {}
    closed: list[tuple[str, int]] = []
    for (m, u), r in rows.items():
        if u.kind != "train":
            routers.setdefault((m, u.seed), []).append(json.dumps(r["router"], sort_keys=True))
            if u.seed in SPLITS and r["router"]["t0"]["acting_tokens"] == 0 and (m, u.seed) not in closed:
                closed.append((m, u.seed))
    differing = [f"{m} split {s}" for (m, s), v in routers.items() if len(set(v)) > 1]
    n_streams, all_streams = sum(map(len, routers.values())), len(models) * sum(u.kind != "train" for u in plan_units(ARM_NAMES, (CHECK_SPLIT, *SPLITS)))
    checks["same_router"] = {"ok": n_streams == all_streams and not differing, "streams": n_streams, "expected": all_streams, "differing": differing}
    say(f"Check 2, the router opens on the same tokens for all arms of a split: {ana._mark(checks['same_router']['ok'])} ({n_streams} of {all_streams} streams compared{'; differs in ' + ', '.join(differing) if differing else ''})")
    if differing:
        fault("all", f"router differs between arms in {', '.join(differing)}")
    leaks = [f"{m}/{u.stem}" for (m, u), r in rows.items() if u.kind == "train" and r["validation_overlap"] != 0]
    n_train, all_train = sum(u.kind == "train" for _, u in rows), len(models) * (1 + len(SPLITS)) * N_TASKS * len(ARM_NAMES)
    checks["validation_disjoint"] = {"ok": n_train == all_train and not leaks, "runs": n_train, "expected": all_train, "units": leaks}
    say(f"Check 3, no validation case among the training or test cases of its task: {ana._mark(checks['validation_disjoint']['ok'])} ({n_train} of {all_train} runs seen, {len(leaks)} with an overlap)")
    if leaks:
        fault("all", "validation cases occur in training or test")
    names = [f"{m} split {s}" for m, s in closed]
    checks["router_closed"] = {"ok": len(closed) <= MAX_CLOSED_PAIRS, "pairs": names}
    say(f"Check 4, at most {MAX_CLOSED_PAIRS} pairs of model and split in which the router opens on no T0 token at or before the last scored position: {ana._mark(len(closed) <= MAX_CLOSED_PAIRS)} ({len(closed)}, left out of every comparison: {', '.join(names) or 'none'})")
    if len(closed) > MAX_CLOSED_PAIRS:
        fault("all", f"router closed on T0 in {len(closed)} pairs")
    checks["chosen_steps"] = {}
    for arm in ARM_NAMES:
        runs = {(m, u): r["steps"] for (m, u), r in rows.items() if u.kind == "train" and u.arm == arm and u.seed in SPLITS}
        n_last = sum(s["stopped"] == s["fixed"] for s in runs.values())
        marked = arm != SPAN and 2 * n_last > len(runs)
        checks["chosen_steps"][arm] = {"marked": marked, "at_last_step": n_last, "runs": len(runs)}
        say(f"Check 5, stopped module is the last one, {arm}: {n_last} of {len(runs)} tasks{' [MARKED: stopping had nothing to do]' if marked else ''}")
        for m in models:
            for s in SPLITS:
                mine = [runs.get((m, Unit(s, arm, i, "train"))) for i in range(1, N_TASKS + 1)]
                say(f"  {m} split {s}, stopped (patience): {', '.join('absent' if x is None else '{stopped} ({patience})'.format(**x) for x in mine)}")
        if marked:
            fault(arm, f"stopping had nothing to do for {arm}")

    if absent:  # nothing is written, and the outcome of the splits that are finished stays unseen
        raise SystemExit("no outcome: " + "; ".join(faults["all"]))

    # ----- comparisons -----
    finals: dict[tuple[str, int, Edit], dict[str, Any]] = {
        (m, u.seed, (u.arm, u.kind)): r["final"] for (m, u), r in rows.items() if u.kind != "train" and u.seed in SPLITS and (m, u.seed) not in closed
    }
    for (m, s, (arm, kind)), f in finals.items():
        if f["kl_t0"] is None or f["kl_t0"] <= 0.0:
            raise SystemExit(f"{m} split {s}, {kind} {arm}: the T0 KL is zero or missing although the router opens, which is an error and not a number")

    def compare(a: Edit, b: Edit, null_ratio: float | None, only: Sequence[str] = MODELS) -> dict[str, Any]:
        logs: dict[int, float] = {}
        lifts: list[float] = []
        carrying: list[float] = []
        for s in SPLITS:
            pairs = [(finals[m, s, a], finals[m, s, b]) for m in only if (m, s, a) in finals and (m, s, b) in finals]
            if pairs:
                logs[s] = _mean([math.log(x["kl_t0"]) - math.log(y["kl_t0"]) for x, y in pairs])
                lifts.append(_mean([x["mean_lift"] - y["mean_lift"] for x, y in pairs]))
                carrying.append(_mean([carrying_lift_difference(x, y) for x, y in pairs]))
        res = ana.infer(list(logs.values()), null_ratio)
        return {"n_splits": res.pop("n_clusters"), **res, "ln_ratio_by_split": logs, "lift_difference": _mean(lifts) if lifts else None, "carrying_lift_difference": _mean(carrying) if carrying else None}

    def fmt(r: dict[str, Any]) -> str:
        if r["ratio"] is None:
            return "no split entered"
        ci = "no interval" if r["ci95"] is None else f"95% CI [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
        p = "" if r["p_two_sided"] is None else f", p = {r['p_two_sided']:.4f} against {r['null_ratio']:g}"
        sign = 1.0 if r["ratio"] < 1.0 else -1.0  # seen from the edit with the lower change
        less = min(sign * r["lift_difference"], sign * r["carrying_lift_difference"])
        note = f" (the edit with the lower change gains less by {-less:.3f}, so that its change is no advantage)" if less < -LIFT_TOLERANCE else ""
        return (
            f"ratio {r['ratio']:.2f}, {ci}, {r['n_splits']} splits{p}; lift difference {r['lift_difference']:+.3f} nats, "
            f"{r['carrying_lift_difference']:+.3f} on the tasks that carry the change{note}"
        )

    say()
    say("## Outcome")
    primary = compare(*PRIMARY, 1.0)
    ci, gaps = primary["ci95"], [g for g in (primary["lift_difference"], primary["carrying_lift_difference"]) if g is not None]
    verdict = decide(ci, gaps, len(closed))
    sentences = unmet(ci, gaps, verdict)
    say(f"PRIMARY: T0 KL after T6, stopped {FREE} over stopped {SPAN}: {fmt(primary)}")
    say(f"VERDICT: claim (stopped, the unconfined edit changes the base skills less than the span) {verdict}{flag(*PRIMARY)}")
    for sentence, missing in sentences.items():
        say(f"  '{sentence}' may be written: {'no, ' + ', and '.join(missing) if missing else 'yes'}{flag(*PRIMARY)}")
    for s, v in primary["ln_ratio_by_split"].items():
        say(f"  split {s}: {math.exp(v):.2f}")

    say()
    say("Second family, Holm")
    second = {name: compare(a, b, null) for name, (a, b, null) in SECOND_FAMILY.items()}
    holm = ana.holm_adjust({k: r["p_two_sided"] for k, r in second.items() if r["p_two_sided"] is not None})
    for name, r in second.items():
        r["p_holm"] = holm.get(name)
        told = ""
        if r["p_holm"] is not None:
            side = "below" if r["ratio"] < r["null_ratio"] else "above"
            told = f"; Holm p = {r['p_holm']:.4f}: " + (f"{side} {r['null_ratio']:g}" if r["p_holm"] < 0.05 else f"not told from {r['null_ratio']:g}")
        say(f"  {name}: {fmt(r)}{told}{flag(*SECOND_FAMILY[name][:2])}")

    say()
    say("Described, not tested")
    described: dict[str, Any] = {"comparisons": {}, "streams": []}
    more = {f"stopped {FREE} over stopped {SPAN}, {m} alone": (*PRIMARY, [m]) for m in models}
    more[f"{FREE} over {SPAN}, both stopped by patience"] = ((FREE, "patience"), (SPAN, "patience"), MODELS)
    more.update({f"patience over stopped, {a}": ((a, "patience"), (a, "stopped"), MODELS) for a in ARM_NAMES})
    for name, (a, b, only) in more.items():
        described["comparisons"][name] = compare(a, b, None, only)
        say(f"  {name}: {fmt(described['comparisons'][name])}")
    for m in models:
        for arm in ARM_NAMES:
            for kind in KINDS:
                mine = [finals[m, s, (arm, kind)] for s in SPLITS if (m, s, (arm, kind)) in finals]
                if not mine:
                    continue
                row = {"model": m, "arm": arm, "kind": kind, "splits": len(mine)}
                row.update({k: _mean([f[k] for f in mine]) for k in ("kl_t0", "mean_lift", "t0_top1", "kl_t0_t5", "wiki_kl")})
                row.update({k: [_mean(xs) for xs in zip(*(f[k] for f in mine))] for k in ("top1", "lift", "kl_t0_by_task")})
                row["olora_over_edit"] = ana.OLORA_KL_T0_T5[m] / row["kl_t0_t5"] if m in MODELS else None
                described["streams"].append(row)
                say(
                    f"  {m} {arm} {kind}, means over {len(mine)} splits: KL on T0 {row['kl_t0']:.4f}, by task alone {' '.join(f'{x:.4f}' for x in row['kl_t0_by_task'])}; "
                    f"lift {row['mean_lift']:.3f} ({' '.join(f'{x:.2f}' for x in row['lift'])}), top-1 on T1 to T6 {_mean(row['top1']):.3f} ({' '.join(f'{x:.2f}' for x in row['top1'])}), top-1 on T0 {row['t0_top1']:.3f}; "
                    f"KL on T0 to T5 {row['kl_t0_t5']:.4f}, O-LoRA over it {'none' if row['olora_over_edit'] is None else format(row['olora_over_edit'], '.1f')}; WikiText-2 KL {row['wiki_kl']:.5f}"
                )

    result = {
        "experiment": EXPERIMENT,
        "checks": checks,
        "faults": faults,
        "primary": primary,
        "verdict": verdict,
        "sentences_unmet_conditions": sentences,
        "second_family": second,
        "described": described,
    }
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "P4_STOPPED_STREAM_REPORT.md").write_text(f"# Edits stopped on validation data in the stream of Suite C1\n\n{body}\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def print_plan(cfg: dict[str, Any], units: Sequence[Unit], out_dir: Path) -> None:
    exp, model = cfg["experiment"], str(cfg["experiment"]["name"]).replace(f"{EXPERIMENT}_", "")
    todo = [u for u in units if unit_status(cfg, u, out_dir) != "current"]
    n_train = sum(u.kind == "train" for u in units)
    print(f"[{EXPERIMENT}] {exp['name']}, output {core._repo_rel_posix(out_dir)}")
    print(f"  departures from the protocol: {', '.join(departures(cfg)) or 'none in the settings'}; the analysis expects arms {', '.join(ARM_NAMES)} and splits {', '.join(map(str, (CHECK_SPLIT, *SPLITS)))}")
    print(f"  arms {', '.join(exp['arms'])}; splits {', '.join(map(str, exp['splits']))}; {cfg['suite_c1']['steps_per_task']} steps per task")
    print(f"  {len(units)} units: {n_train} training runs and {len(units) - n_train} streams, {len(units) - len(todo)} on disk")
    stored = core._resolve_repo_path(exp["equal_gain_run"]) / "units"
    seconds: float | None = 0.0
    for arm in exp["arms"]:
        for kind, pattern in (("train", f"seed_*/c1_t[0-9][0-9]_{arm}.json"), ("stream", f"seed_*/c1_routed_{arm}.json")):
            times = [float(json.loads(p.read_text(encoding="utf-8"))["wall_time_s"]) for p in sorted(stored.glob(pattern))]
            n = sum(u.arm == arm and (u.kind == "train") == (kind == "train") for u in todo)
            seconds = seconds + n * _mean(times) if times and seconds is not None else None
    if seconds is None:
        print(f"  no estimate of the time: the equal-gain units are missing under {core._repo_rel_posix(stored)}")
    else:
        print(f"  about {seconds / 3600:.1f} h for {len(todo)} units, each at the mean time of the equal-gain unit of its arm (6 threads; streams that repeat another kind cost nothing)")
    print(f"  check 1 will use the T0 KL after T6 at split {CHECK_SPLIT}, within 1%:")
    for arm, want in REGISTERED_KL.get(model, {}).items():
        row = core._read_json_or_none(stored / f"seed_{CHECK_SPLIT}" / f"c1_routed_{arm}.json")
        print(f"    {arm}: {want:.4f} (stored {'not found' if row is None else format(row['routed']['summary']['final_forget_kl_t0'], '.4f')})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=None, help="one file for a campaign; with --analyze both, which is the default there")
    ap.add_argument("--num-threads", type=int, default=eg.DEFAULT_THREADS, help=f"at most {eg.MAX_THREADS}")
    ap.add_argument("--resume", action="store_true", help="continue a campaign; finished units are kept")
    ap.add_argument("--go-on", action="store_true", help="go on after split 42 although its fixed edits miss the stored KL (check 1)")
    ap.add_argument("--dry-run", action="store_true", help="check settings, inputs and output folder and print the plan; loads no model")
    ap.add_argument("--analyze", action="store_true", help="analyze the units of both models; an unfinished campaign gets its checks only")
    args = ap.parse_args(argv)
    if not (1 <= args.num_threads <= eg.MAX_THREADS):
        raise SystemExit(f"--num-threads must lie between 1 and {eg.MAX_THREADS}, got {args.num_threads}")
    if args.analyze:
        cfgs = [eg.load_config(c) for c in args.config or DEFAULT_CONFIGS]
        analyze(cfgs, core._resolve_repo_path(cfgs[0]["experiment"]["output_root"]).parent)
        return
    if args.config is None or len(args.config) != 1:
        raise SystemExit("a campaign takes one --config")

    cfg = eg.load_config(args.config[0])
    exp, mcfg = cfg["experiment"], cfg["model"]
    eg.check_config(cfg)
    if set(exp["arms"]) - set(ARM_NAMES):
        raise SystemExit(f"arms must be among {', '.join(ARM_NAMES)}")
    units = plan_units(exp["arms"], exp["splits"])
    out_dir = core._resolve_repo_path(exp["output_root"])
    check_output(cfg, units, out_dir, resume=args.resume or args.dry_run)
    for repo in (mcfg["model_id"], mcfg["primary_sae"]["repo_id"]):
        print(f"[{EXPERIMENT}] found in the local cache: {eg._cached_weights(str(repo))}")
    suite_a = build_suite_a_dataset(seed=42, use_wikitext=bool(exp["use_wikitext"]))
    streams = {
        int(s): eg.with_answer_openings(cfg, eg.build_streams(suite_a, int(s), int(cfg["equal_gain"]["registered_split_seed"])))
        for s in exp["splits"]
    }
    for s, st in streams.items():
        eg.verify_p4_zero_leakage(suite_a, suite_c1=st.c1, suite_c2=st.c2, strict=True)
        if any(validation_overlap(t) for t in st.tasks("c1")):
            raise SystemExit(f"split {s}: a validation case occurs among the training or test cases of its task")
    print_plan(cfg, units, out_dir)
    if args.dry_run:
        print(f"[{EXPERIMENT}] DRY RUN: no model loaded, nothing written")
        return

    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(int(exp["num_interop_threads"]))
    except RuntimeError:
        pass
    eg.write_provenance(out_dir, provenance(cfg, wikitext_source=suite_a.wikitext_source))
    runner = CachedTailRunner.from_pretrained(
        str(mcfg["model_id"]),
        hook_layer=int(mcfg["hook_layer"]),
        hook_site=str(mcfg["hook_site"]),
        deeper_layer=int(mcfg["deeper_layer"]),
        cpu_bf16=bool(exp["cpu_bf16"]),
        local_files_only=bool(exp["local_files_only"]),
        num_threads=args.num_threads,
    )
    if float(runner.final_logit_softcapping or 0.0) != float(mcfg["final_logit_softcapping"] or 0.0):
        raise SystemExit(f"expected softcap {mcfg['final_logit_softcapping']}, got {runner.final_logit_softcapping}")
    saes, _ = core.load_model_saes_from_cfg(cfg, need_multilayer=False, need_controls=False)
    t0 = time.perf_counter()
    model = str(exp["name"]).replace(f"{EXPERIMENT}_", "")
    run_campaign(StreamBench(cfg, runner, saes[int(mcfg["hook_layer"])], suite_a), streams, units, out_dir, registered=REGISTERED_KL.get(model), go_on=args.go_on)
    print(f"[{EXPERIMENT}] done in {(time.perf_counter() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()

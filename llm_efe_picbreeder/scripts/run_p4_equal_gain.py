r"""Runs of experiment 3 of ``docs/hypotheses_2026-12-21_protocols.md``: span against unconfined edit at equal gain.

The registered Suites C1 and C2 of Paper 4 compare edits after equal numbers of steps. Here every edit is
measured at eight points of its training, so that ``scripts/analyze_p4_equal_gain.py`` can compare the change
on the base skills at equal held-out gain. Set-up, router, atoms, seeds, minibatches and optimizer are those of
``plasticity/p4_runner_core.py``.

Arms (all behind the same router, one module per task, frozen after its task):

``span64``            write confined to 64 recruited SAE atoms, seeds 42 and 137.
``free_r4``           unconfined edit of rank 4, seeds 42 and 137.
``free_r4_slow``      ``free_r4`` with the learning rate of its write matrix ``W_val`` multiplied by
                      $\sqrt{64 / d}$, seed 42.
``routed_lora_r4``    LoRA of rank 4 on the q and v projections of the tail, seed 42.
``routed_loreft_r4``  LoReFT-style edit of rank 4, Suite C1 only, seed 42, described and not tested.

One arm was added later, for experiment E1 (``docs/reading-rules_2026-12-28_e1.md``) and is not part of experiment 3:

``span64_attr``       ``span64`` with its 64 atoms chosen by the gradient of the task loss instead of by activation,
                      seeds 42 and 137.

Two arms were added for experiment E3 (``docs/reading-rules_2026-12-29_e3.md``). Each is trained with a loss that
preserves the outputs on off-topic text beside the loss of the task:

``free_r4_pres``      ``free_r4`` with the preservation loss, seeds 42 and 137.
``span64_attr_pres``  ``span64_attr`` with the preservation loss, seeds 42 and 137.

Two arms were added for experiment E6 (``docs/reading-rules_2026-12-30_e6.md``), spans that hold no SAE atom:

``span64_pca_attr``   the 64 directions chosen by the rule of ``span64_attr`` among the principal components of the
                      background hidden states instead of among the SAE decoder directions, seeds 42 and 137.
``span64_rand``       64 random orthonormal directions, drawn anew for every task and seed, seeds 42 and 137.

One arm was added for experiment E7 (``docs/reading-rules_2026-12-30_e7.md``), a span that uses no dictionary:

``span64_grad``       the 64 leading right singular vectors of the task's loss gradient over its training tokens,
                      seeds 42 and 137.

Three arms were added for experiment E8 (``docs/reading-rules_2026-12-30_e8.md``), the size of the span:

``span16_attr``, ``span256_attr``, ``span1024_attr``
                      ``span64_attr`` with 16, 256 or 1024 atoms, seeds 42 and 137.

Tasks are the outer loop and arms the inner one. The router registers a task before any arm trains on it, and
since registration reads the data only, the arms share one router per suite and seed. Seed 42 keeps the
registered split of the cases; any other seed permutes the case list of every task before the split.

A unit is one arm on one task at one seed. It writes ``units/seed_<s>/<suite>_t<nn>_<arm>.json`` (the
measurements) and a ``.pt`` file beside it (the module at every snapshot). After Suite C1 at seed 42 each arm is
also evaluated behind its router exactly as in the registered run (``c1_routed_<arm>.json``). With ``--resume``
a unit is kept if its fingerprint, the hash of every setting that determines it, is the current one.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import math
import os
import random
import sys
import time
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Sequence

DEFAULT_THREADS = 6
MAX_THREADS = 8


def _early_threads(argv: list[str], default: int = DEFAULT_THREADS) -> int:
    """Read ``--num-threads`` before NumPy and PyTorch are imported so BLAS and OpenMP honor it."""
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(min(MAX_THREADS, _early_threads(sys.argv[1:])))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT / "llm_efe_picbreeder" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from efe_picbreeder.provenance import (  # noqa: E402
    build_provenance,
    code_diff_sha256,
    config_hash,
    git_commit,
    read_provenance,
    write_provenance,
)
from llm_efe_picbreeder.grafting import benchmark_suites  # noqa: E402
from llm_efe_picbreeder.grafting.benchmark_suites import (  # noqa: E402
    SKILL_NAMES,
    PromptContinuationItem,
    SuiteADataset,
    build_suite_a_dataset,
    compute_kl_divergence,
)
from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner  # noqa: E402
from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402
from llm_efe_picbreeder.plasticity import stress_tasks_p4  # noqa: E402
from llm_efe_picbreeder.plasticity.baselines_p4 import RoutedPerTaskLoReFTGraft, RoutedPerTaskTailLoRA  # noqa: E402
from llm_efe_picbreeder.plasticity.dark_matter_audit import SafeTailEvaluator  # noqa: E402
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import (  # noqa: E402
    DynamicModularSAEGraft,
    recruit_attributed_sae_atoms,
    recruit_differential_sae_atoms,
    recruit_nested_sae_atoms,
)
from llm_efe_picbreeder.plasticity.kv_residual_graft import KVFreeResidualGraft  # noqa: E402
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import (  # noqa: E402
    SuiteC1Stream,
    SuiteC2Stream,
    build_suite_c1_stream,
    build_suite_c2_stream,
    verify_p4_zero_leakage,
)
from llm_efe_picbreeder.plasticity.trigger_routing import (  # noqa: E402
    HeldOpenSlotGate,
    HybridSAEKeyGate,
    fit_layer_background_stats,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE  # noqa: E402

EXPERIMENT = "p4_equal_gain"
UNIT_SCHEMA = 1
N_TASKS: dict[str, int] = {"c1": 6, "c2": 16}  # T13 to T16 follow the twelve tasks of Suite C2 as steps 13 to 16


# ---------------------------------------------------------------------------
# Arms, units, configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    """One kind of edit. ``basis`` names the entry of ``WRITE_BASES`` that a span writes into."""

    name: str
    family: str  # "span", "free", "loreft" or "lora"
    every_seed: bool = False  # False: at the registered split seed only
    suites: tuple[str, ...] = ("c1", "c2")
    slowed: bool = False
    basis: str = ""
    preservation: bool = False  # trained with the preservation loss on off-topic text (experiment E3)
    atoms: int = 0  # size of the span where it differs from equal_gain.span_atoms (experiment E8)


ARMS: dict[str, ArmSpec] = {
    a.name: a
    for a in [
        ArmSpec("span64", "span", every_seed=True, basis="recruited"),
        ArmSpec("free_r4", "free", every_seed=True),
        ArmSpec("free_r4_slow", "free", slowed=True),
        ArmSpec("routed_lora_r4", "lora"),
        ArmSpec("routed_loreft_r4", "loreft", suites=("c1",)),
        ArmSpec("span64_attr", "span", every_seed=True, basis="attributed"),  # experiment E1
        ArmSpec("free_r4_pres", "free", every_seed=True, preservation=True),  # experiment E3
        ArmSpec("span64_attr_pres", "span", every_seed=True, basis="attributed", preservation=True),  # experiment E3
        ArmSpec("span64_pca_attr", "span", every_seed=True, basis="pca_attributed"),  # experiment E6
        ArmSpec("span64_rand", "span", every_seed=True, basis="random"),  # experiment E6
        ArmSpec("span64_grad", "span", every_seed=True, basis="gradient"),  # experiment E7
        ArmSpec("span16_attr", "span", every_seed=True, basis="attributed", atoms=16),  # experiment E8
        ArmSpec("span256_attr", "span", every_seed=True, basis="attributed", atoms=256),  # experiment E8
        ArmSpec("span1024_attr", "span", every_seed=True, basis="attributed", atoms=1024),  # experiment E8
    ]
}
# Module seeds of the registered code are seed * 100 + step * k, plus an offset (p4_runner_core.py).
_SEED_STEP: dict[str, int] = {"span": 31, "free": 43, "loreft": 47, "lora": 53}


@dataclass(frozen=True)
class Unit:
    kind: str  # "train" or "routed"
    suite: str
    step: int  # 1-based position of the task in its suite; 0 for a routed evaluation
    seed: int
    arm: str

    @property
    def stem(self) -> str:
        middle = "routed" if self.kind == "routed" else f"t{self.step:02d}"
        return f"units/seed_{self.seed}/{self.suite}_{middle}_{self.arm}"


def plan_units(arms: Sequence[str], seeds: Sequence[int], registered_seed: int, suites: Sequence[str] | None = None) -> list[Unit]:
    """All units in the order in which they run: seed, suite, task, arm; then the routed evaluations of Suite C1.

    ``suites`` restricts the plan to some of the suites; a unit does not depend on which other units are planned.
    """
    units: list[Unit] = []
    for seed in seeds:
        active = [ARMS[a] for a in arms if ARMS[a].every_seed or int(seed) == int(registered_seed)]
        for suite, n_tasks in N_TASKS.items():
            if suites is not None and suite not in suites:
                continue
            here = [a for a in active if suite in a.suites]
            units += [Unit("train", suite, step, int(seed), a.name) for step in range(1, n_tasks + 1) for a in here]
            if suite == "c1" and int(seed) == int(registered_seed):
                units += [Unit("routed", suite, 0, int(seed), a.name) for a in here]
    return units


def load_config(path: str | Path) -> dict[str, Any]:
    with open(core._resolve_repo_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_config(cfg: dict[str, Any]) -> None:
    """Refuse settings under which the arms would not be the ones of the protocol."""
    eg = cfg["equal_gain"]
    unknown = [a for a in cfg["experiment"]["arms"] if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known are {sorted(ARMS)}")
    ranks = {int(cfg["suite_c1"]["read_rank"]), int(cfg["suite_c2"]["read_rank"]), int(cfg["suite_c2"]["kv_rank"]), int(eg["rank"])}
    if len(ranks) != 1:
        raise SystemExit(f"span and unconfined edit must read with the same rank, got {sorted(ranks)}")
    if core.p4_train_gate(cfg) != "floored":
        raise SystemExit(
            "routing.train_gate has no effect here: train_with_snapshots trains every edit through the gate of the registered "
            "runs, at least 0.25 on every content token, so that such a run would carry a wrong label"
        )
    if any(ARMS[a].preservation for a in cfg["experiment"]["arms"]) and not float(eg.get("preservation_weight", 0.0)) > 0.0:
        raise SystemExit("an arm with the preservation loss needs equal_gain.preservation_weight above zero")
    if int(eg["span_atoms"]) not in _c1_block_sizes(cfg):
        raise SystemExit(f"span_atoms={eg['span_atoms']} is not a block size of the registered recruitment")


def differences_from_registered(cfg: dict[str, Any]) -> list[str]:
    """Keys of the model, routing, suite and control blocks whose value differs from the registered run's."""
    ref = load_config(cfg["experiment"]["registered_config"])
    ref["controls"] = core.p4_controls(ref)
    blocks = ("model", "routing", "suite_c1", "suite_c2", "controls")
    return [f"{b}.{k}" for b in blocks for k, v in cfg[b].items() if ref[b].get(k, "<absent>") != v]


def snapshot_steps(cfg: dict[str, Any], suite: str) -> list[int]:
    last = int(cfg[f"suite_{suite}"]["steps_per_task"])
    return sorted({int(s) for s in cfg["equal_gain"]["snapshot_steps"] if int(s) < last} | {last})


def slow_factor(span_atoms: int, d_model: int) -> float:
    r"""Factor $\sqrt{m / d}$ on the learning rate of ``W_val`` in the slowed arm.

    Adam moves every entry of a fresh matrix by about the learning rate, so one step on a write into $d$
    coordinates is about $\sqrt{d / m}$ times longer than one on $m$ unit directions.
    """
    return math.sqrt(float(span_atoms) / float(d_model))


def module_seed(cfg: dict[str, Any], arm: ArmSpec, suite: str, seed: int, step: int) -> int:
    """Seed of a module's read matrix: the registered one, except that at a permuted split the edits share the span's."""
    eg = cfg["equal_gain"]
    family = arm.family
    if family == "free" and int(seed) != int(eg["registered_split_seed"]):
        family = "span"
    offset = {
        "span": int(eg["span_atoms"]) if suite == "c1" else 0,
        "free": int(eg["rank"]) if suite == "c1" else 0,
        "loreft": int(cfg["controls"]["routed_peft_rank"]),
        "lora": int(cfg["controls"]["routed_peft_rank"]),
    }[family]
    return int(seed) * 100 + int(step) * _SEED_STEP[family] + offset


def learning_rate(cfg: dict[str, Any], arm: ArmSpec, suite: str) -> float:
    if arm.family == "lora":
        return float(cfg["controls"]["routed_lr_lora"])
    if arm.family == "loreft":
        return float(cfg["controls"]["routed_lr_loreft"])
    return float(cfg[f"suite_{suite}"]["lr_modular"])


# ---------------------------------------------------------------------------
# Task streams and the permutation of their cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Streams:
    c1: SuiteC1Stream
    c2: SuiteC2Stream
    moved: dict[str, int]  # cases per task that changed split; empty for the registered split

    def tasks(self, suite: str) -> list[Any]:
        return list(self.c1.tasks) if suite == "c1" else list(self.c2.tasks) + list(self.c2.probe_tasks_t13_t16)


@contextmanager
def permuted_cases(seed: int) -> Iterator[dict[str, int]]:
    """Permute the case list of every task while the suite builders run.

    Each builder hands its list of (stem, continuation) pairs to one helper that cuts it into splits and puts
    the stems into the framings of the split. For the duration of the context these two helpers receive a
    permuted list. The cut and the framings are untouched, so a case that moves into another split is phrased as
    that split's prompts are. Yields the number of cases per task that changed split.
    """
    expand, pack = benchmark_suites._expand_split_disjoint_rows, stress_tasks_p4._pack_stress_task
    moved: dict[str, int] = {}

    def _permute(key: str, cases: Sequence[tuple[str, str]], cuts: Sequence[int]) -> list[tuple[str, str]]:
        order = list(range(len(cases)))
        random.Random(f"{int(seed)}:{key}").shuffle(order)
        moved[key] = sum(bisect_right(cuts, new) != bisect_right(cuts, old) for new, old in enumerate(order))
        return [cases[i] for i in order]

    def _expand(cases: Sequence[tuple[str, str]], framings: Sequence[str]) -> list[tuple[str, str]]:
        return expand(_permute(f"C1_T{len(moved) + 1}", cases, (16, 24)), framings)  # 16 train, 8 validation, 16 test

    def _pack(**kw: Any) -> Any:
        names = ("train_cases", "test_cases", "para_cases")
        n_tr, n_te, _ = (len(kw[n]) for n in names)
        cases = _permute(str(kw["task_id"]), [c for n in names for c in kw[n]], (n_tr, n_tr + n_te))
        kw.update(train_cases=cases[:n_tr], test_cases=cases[n_tr : n_tr + n_te], para_cases=cases[n_tr + n_te :])
        return pack(**kw)

    benchmark_suites._expand_split_disjoint_rows, stress_tasks_p4._pack_stress_task = _expand, _pack
    try:
        yield moved
    finally:
        benchmark_suites._expand_split_disjoint_rows, stress_tasks_p4._pack_stress_task = expand, pack


def with_answer_openings(cfg: dict[str, Any], streams: Streams) -> Streams:
    """The streams under ``experiment.answer_openings``."""
    return Streams(core.p4_answer_openings(cfg, streams.c1), core.p4_answer_openings(cfg, streams.c2), streams.moved)


def build_streams(suite_a: SuiteADataset, seed: int, registered_seed: int) -> Streams:
    if int(seed) == int(registered_seed):
        return Streams(build_suite_c1_stream(suite_a), build_suite_c2_stream(suite_a), {})
    with permuted_cases(seed) as moved:
        return Streams(build_suite_c1_stream(suite_a), build_suite_c2_stream(suite_a), moved)


# ---------------------------------------------------------------------------
# Training with snapshots
# ---------------------------------------------------------------------------


def train_with_snapshots(
    runner: CachedTailRunner,
    mod: Any,
    task_idx: int,
    train_pack: dict[str, Any],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    snapshot_steps: Sequence[int],
    on_snapshot: Callable[[int, list[float]], None],
    slow_param: nn.Parameter | None = None,
    slow_factor: float = 1.0,
    extra_loss: Callable[[], torch.Tensor] | None = None,
) -> list[float]:
    """``core.train_modular_single_task`` with a callback after the given steps; returns the loss of every step.

    The callback must not draw from the minibatch generator, which is local to this function. With
    ``slow_param`` that parameter forms a second Adam group whose rate is ``lr * slow_factor``. ``extra_loss`` is
    added to the loss of every step before the gradient; the returned losses are those of the task alone.
    """
    c_tr, pp_tr, pv_tr, tgt_tr = (train_pack[k] for k in ("cache", "pp", "pv", "tgt"))
    params = [p for p in mod.modules_list[int(task_idx)].parameters() if p.requires_grad]
    if slow_param is None:
        opt = torch.optim.Adam(params, lr=float(lr))
    else:
        rest = [p for p in params if p is not slow_param]
        opt = torch.optim.Adam([{"params": rest}, {"params": [slow_param], "lr": float(lr) * float(slow_factor)}], lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    losses: list[float] = []
    for st in range(1, int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        sub = c_tr.slice_batch(idx)
        h_g = mod.forward_active_task_train(sub.hidden_at_hook, sub.content_mask, int(task_idx))  # (B, S, d)
        lg = runner.forward_tail(h_g, sub, position_indices=pp_tr.index_select(0, idx)).logits.float()  # (B, k, V)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        (loss if extra_loss is None else loss + extra_loss()).backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        opt.step()
        losses.append(float(loss.item()))
        if st in snapshot_steps:
            on_snapshot(st, losses)
    return losses


# ---------------------------------------------------------------------------
# Model-side state and measurements
# ---------------------------------------------------------------------------


@contextmanager
def attached(graft: nn.Module) -> Iterator[nn.Module]:
    """Attach a tail LoRA for the duration of the context; the hook-layer grafts need nothing."""
    if isinstance(graft, RoutedPerTaskTailLoRA):
        with graft:
            yield graft
    else:
        yield graft


@contextmanager
def held_open(graft: Any, slot: int) -> Iterator[Any]:
    """The graft with gate 1 for ``slot`` on every token. The LoReFT and LoRA grafts have no ``with_router``."""
    gate = HeldOpenSlotGate(graft.d_model, slot, len(graft.modules_list))
    if hasattr(graft, "with_router"):
        yield graft.with_router(gate)
        return
    router, graft.router = graft.router, gate
    try:
        yield graft
    finally:
        graft.router = router


@contextmanager
def _lora_change(graft: Any, slot: int, out: list[float]) -> Iterator[None]:
    r"""Append $\lVert \tfrac{\alpha}{r} B A x \rVert / \lVert W x \rVert$, averaged over the edited tokens, per projection call."""
    hooks = []
    if isinstance(graft, RoutedPerTaskTailLoRA):
        for parent, name, base_layer in graft._handles:
            j = getattr(parent, name).slot

            def _hook(_m: nn.Module, args: tuple[torch.Tensor, ...], base_out: torch.Tensor, _j: int = j) -> None:
                task, gate = graft.modules_list[slot], graft._ctx[1]  # gate: (B, S)
                delta = F.linear(F.linear(args[0].float(), task.A[_j]), task.B[_j]) * graft.scaling  # (B, S, out_j)
                rel = delta.norm(dim=-1) / base_out.float().norm(dim=-1).clamp_min(1e-12)
                out.append(float((rel * gate).sum() / gate.sum()))

            hooks.append(base_layer.register_forward_hook(_hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


class Bench:
    """Frozen model, SAE, background statistics and T0 prompts: everything that the units share.

    The splits are cached with the calls and lengths of ``run_p4_cli``. Only the hook layer is needed, whose
    activations do not depend on the other sites of the registered multi-layer arm.
    """

    def __init__(self, cfg: dict[str, Any], runner: CachedTailRunner, sae: PureTorchSAE, suite_a: SuiteADataset) -> None:
        self.cfg, self.runner, self.sae, self.suite_a = cfg, runner, sae, suite_a
        self.layer = int(cfg["model"]["hook_layer"])
        self.safe_eval = SafeTailEvaluator(
            runner,
            continuation_force_consensus=True,
            continuation_fp32_lm_head=False,
            **core.p4_guard_settings(cfg),
        )
        self.off_dorm = core.cache_off_topic_split(
            runner, self.safe_eval, suite_a.off_dormancy_train, max_length=32, last_k=4, tag="off_dorm"
        )
        self.bg = fit_layer_background_stats(
            self.layer,
            self.off_dorm["h_layers"][self.layer],
            self.off_dorm["cache"].content_mask,
            sae=sae,
            shrinkage=float(cfg["routing"]["shrinkage"]),
            whitening=str(cfg["routing"].get("whitening", "dense")),
        )
        evo = [it for s in SKILL_NAMES for it in (suite_a.evo_v0[s] + suite_a.evo_v1[s])]
        self.t0_evo = self._pack(evo, 32, base_tail=False, tag="t0_evo")
        n = int(cfg["equal_gain"]["t0_prompts_per_family"])
        t0 = [it for s in SKILL_NAMES for it in (suite_a.test_std[s][:n] + suite_a.test_para[s][:n])]
        self.t0_snapshot = self._pack(t0, 44, base_tail=True, tag="t0_snapshot")

    def _pack(self, items: Sequence[PromptContinuationItem], max_length: int, *, base_tail: bool, tag: str) -> dict[str, Any]:
        return core.cache_prompt_continuation_split(
            self.runner, self.safe_eval, items, max_length=max_length, compute_base_tail=base_tail, tag=tag
        )

    def prompt_pack(self, items: Sequence[PromptContinuationItem], suite: str, *, base_tail: bool, tag: str) -> dict[str, Any]:
        return self._pack(items, int(self.cfg[f"suite_{suite}"]["max_length"]), base_tail=base_tail, tag=tag)

    def new_router(self) -> HybridSAEKeyGate:
        router = core._build_hybrid_router(self.bg, self.sae, self.cfg["routing"])
        core._register_t0_anchors(router, self.t0_evo, self.bg, self.layer)
        return router

    def new_graft(self, arm: ArmSpec, suite: str, router: HybridSAEKeyGate) -> Any:
        s_cfg, ctl = self.cfg[f"suite_{suite}"], self.cfg["controls"]
        rho = float(s_cfg["rho_cap"])
        if arm.family == "span":
            return DynamicModularSAEGraft(router, self.bg.mu_off, layer_idx=self.layer, read_rank=int(s_cfg["read_rank"]), rho_cap=rho)
        if arm.family == "free":
            return KVFreeResidualGraft(router, self.bg.mu_off, layer_idx=self.layer, rank=int(self.cfg["equal_gain"]["rank"]), rho_cap=rho)
        rank = int(ctl["routed_peft_rank"])
        if arm.family == "loreft":
            return RoutedPerTaskLoReFTGraft(router, layer_idx=self.layer, rank=rank, rho_cap=rho)
        return RoutedPerTaskTailLoRA(router, self.runner, layer_idx=self.layer, rank=rank, alpha=float(ctl["routed_lora_alpha"]))

    @cached_property
    def holdout(self) -> dict[str, Any]:
        r"""Off-topic training passages with the unedited model's log-probabilities at their last positions.

        These are the passages that the background statistics and the router use; none is an evaluation prompt.
        """
        cache = self.off_dorm["cache"]
        pos, mask = cache.valid_last_k_indices, cache.valid_last_k_mask  # (B, k)
        with torch.no_grad():
            logits = self.runner.forward_tail(cache.hidden_at_hook, cache, position_indices=pos).logits.float()  # (B, k, V)
        return {"cache": cache, "pos": pos, "mask": mask.float(), "log_p": F.log_softmax(logits, dim=-1)}

    def preservation_loss(self, graft: Any, slot: int, idx: torch.Tensor) -> torch.Tensor:
        r"""Mean $\mathrm{KL}(p_{\mathrm{base}} \Vert p_{\mathrm{edit}})$ on the holdout passages ``idx``, gate held at 1.

        The gate is that of the measurement of the change (``evaluate``): the module's write on every content token.
        """
        h = self.holdout
        sub = h["cache"].slice_batch(idx)
        edited = graft.forward_active_task_train(sub.hidden_at_hook, sub.content_mask, int(slot), min_train_gate=1.0)
        logits = self.runner.forward_tail(edited, sub, position_indices=h["pos"].index_select(0, idx)).logits.float()
        base_lp, mask = h["log_p"].index_select(0, idx), h["mask"].index_select(0, idx)  # (B, k, V), (B, k)
        kl = (base_lp.exp() * (base_lp - F.log_softmax(logits, dim=-1))).sum(dim=-1)  # (B, k)
        return (kl * mask).sum() / mask.sum().clamp_min(1.0)

    @cached_property
    def background_components(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Principal directions ``(r, d)`` of the background hidden states at the hook layer and their spread ``(r,)``."""
        mask = self.off_dorm["cache"].content_mask.bool()  # (B, S)
        return principal_directions(self.off_dorm["h_layers"][self.layer].detach().float()[mask])

    def write_basis(self, arm: ArmSpec, suite: str, train_pack: dict[str, Any], module_seed_: int = 0) -> torch.Tensor | None:
        """The directions ``(m, d)`` that a span writes into; ``module_seed_`` seeds the random span of experiment E6."""
        if not arm.basis:
            return None
        if arm.atoms:
            if arm.basis != "attributed":
                raise ValueError(f"{arm.name}: a span size of its own is defined for attributed atoms only")
            return _attributed_atoms(self, suite, train_pack, arm.atoms)
        if arm.basis == "random":
            return random_directions(int(self.runner.d_model), int(self.cfg["equal_gain"]["span_atoms"]), module_seed_)
        return WRITE_BASES[arm.basis](self, suite, train_pack)

    @staticmethod
    def add_module(arm: ArmSpec, graft: Any, basis: torch.Tensor | None, seed: int) -> nn.Module:
        return graft.add_task_module(basis, seed=seed) if arm.family == "span" else graft.add_task_module(seed=seed)

    @cached_property
    def routed_splits(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
        """T0, WikiText and integrity splits, base integrity and base step 0 of the registered evaluation."""
        runner, se, sa = self.runner, self.safe_eval, self.suite_a
        t0_test = [it for s in SKILL_NAMES for it in (sa.test_std[s] + sa.test_para[s])]
        splits = {
            "t0_test": self._pack(t0_test, 44, base_tail=True, tag="t0_test"),
            "off_test_wiki": core.cache_off_topic_split(runner, se, sa.off_test_wikitext, max_length=48, last_k=4, tag="off_wiki"),
            "integrity_32": core.cache_integrity_probe(runner, se, sa.integrity_probe_32, max_length=56, max_target_tokens=6),
        }
        m0, lg0 = core.eval_continuation_split(se, splits["t0_test"], force_consensus=True, tag="base_t0", return_logits=True)
        wiki = core.eval_off_topic_kl(se, splits["off_test_wiki"], single_mod=None, force_consensus=True, tag="base_wiki")
        base0 = {"t0_metrics": m0, "t0_logits": lg0, "wiki": wiki, "fp32_lm_head": False}
        return splits, core.evaluate_integrity_probe_base(splits["integrity_32"]), base0

    @cached_property
    def _float32(self) -> tuple[CachedTailRunner, SafeTailEvaluator, dict[str, Any]]:
        """Float32 copy of the tail blocks, final norm and head, with the T0 prompts and their base logits.

        The prefix is not repeated: base and edited passes both start from the stored hook activations, so the KL
        contains no rounding of the bf16 tail. The weights are the bf16 weights of the runs.
        """
        r = self.runner
        r32 = copy.copy(r)
        r32.dtype = torch.float32
        r32._layers = list(r._layers[: r.num_prefix_layers]) + [copy.deepcopy(blk).float() for blk in r.tail_layers]
        r32._final_norm = copy.deepcopy(r._final_norm).float()
        r32.model = SimpleNamespace(config=r.model.config, lm_head=copy.deepcopy(r.model.lm_head).float())
        se32 = SafeTailEvaluator(r32, **core.p4_guard_settings(self.cfg))
        c = self.t0_snapshot["cache"]
        h32 = c.hidden_at_hook.float()
        cache = dataclasses.replace(c, hidden_at_hook=h32, tail_ctx=r32._build_layer_ctx(h32, c.attention_mask))
        cache.base_logits = core._continuation_base_logits(
            se32, cache, self.t0_snapshot["pp"], eval_fp32_lm_head=False, tag="t0_snapshot_fp32"
        )
        cache.base_log_probs = None
        return r32, se32, {**self.t0_snapshot, "cache": cache}

    def _t0_kl(self, safe_eval: SafeTailEvaluator, pack: dict[str, Any], held: Any) -> tuple[float, dict[str, float]]:
        r"""$\mathrm{KL}(p_{\mathrm{base}} \Vert p_{\mathrm{edit}})$ on the T0 prompts, as ``t0_forget_kl`` of the registered runs."""
        m, lg = core.eval_continuation_split(safe_eval, pack, single_mod=held, tag="t0_snapshot", return_logits=True)
        assert lg is not None
        return float(compute_kl_divergence(pack["cache"].base_logits, lg, pack["pv"])["mean_kl"]), m

    def _t0_kl_float32(self, graft: Any, slot: int) -> float:
        if not isinstance(graft, RoutedPerTaskTailLoRA):
            _, se32, pack32 = self._float32
            with held_open(graft, slot) as held:
                return self._t0_kl(se32, pack32, held)[0]
        graft.detach()  # before the first copy of the tail is made, so that it holds the plain projections
        r32, se32, pack32 = self._float32
        graft._runner = [r32]
        try:
            with graft, held_open(graft, slot) as held:
                return self._t0_kl(se32, pack32, held)[0]
        finally:
            graft._runner = [self.runner]
            graft.attach()

    @torch.no_grad()
    def evaluate(self, graft: Any, slot: int, match_pack: dict[str, Any], test_pack: dict[str, Any]) -> dict[str, Any]:
        """Lift on the matching and test prompts and change on the T0 prompts with the gate held at 1."""
        changes: list[float] = []
        with held_open(graft, slot) as held:
            lift = {
                k: core.eval_continuation_split(self.safe_eval, p, single_mod=held, tag=k)[0]["mean_logprob_lift"]
                for k, p in (("matching", match_pack), ("test", test_pack))
            }
            with _lora_change(graft, slot, changes):
                kl, t0 = self._t0_kl(self.safe_eval, self.t0_snapshot, held)
            if not changes:
                c = self.t0_snapshot["cache"]
                dh = held.forward_delta(c.hidden_at_hook, c.content_mask)  # (B, S, d)
                changes.append(float((dh.float().norm(dim=-1) / c.h_norm[..., 0].clamp_min(1e-12))[c.content_mask].mean()))
        small = kl < float(self.cfg["equal_gain"]["kl_float32_below"])
        return {
            "lift_matching": float(lift["matching"]),
            "lift_test": float(lift["test"]),
            "kl_t0": self._t0_kl_float32(graft, slot) if small else kl,
            "kl_t0_bf16": kl,
            "kl_in_float32": bool(small),
            "t0_top1": float(t0["top1_acc"]),
            "relative_edit_norm": sum(changes) / len(changes),
        }


def _c1_block_sizes(cfg: dict[str, Any]) -> list[int]:
    return sorted({int(x) for x in cfg["suite_c1"]["m_grid"]} | {8, 16, 64, 256})


def _recruited_atoms(bench: Bench, suite: str, train_pack: dict[str, Any]) -> torch.Tensor:
    """The task's recruited SAE atoms ``(m, d)``, by the function that the suite's registered runs use."""
    h, m = core._gather_pred_h(train_pack, bench.layer), int(bench.cfg["equal_gain"]["span_atoms"])
    lam = float(bench.cfg["routing"]["lambda_bg"])
    if suite == "c1":
        return recruit_nested_sae_atoms(bench.bg, bench.sae, h, m_values=_c1_block_sizes(bench.cfg), lambda_bg=lam)[1][m]
    return recruit_differential_sae_atoms(bench.bg, bench.sae, h, top_m=m, lambda_bg=lam)[1]


def task_loss_gradient(runner: CachedTailRunner, train_pack: dict[str, Any], *, batch_size: int = 12) -> torch.Tensor:
    r"""$\partial L / \partial h_t$ of the task's training loss at the unedited model, on content tokens ``(n_tok, d)``.

    $L$ is the loss of ``train_with_snapshots`` over all training prompts at once, the cross-entropy on the
    continuation tokens divided by their number. The model is frozen; only the hook activation takes a gradient.
    """
    cache, pp, pv, tgt = (train_pack[k] for k in ("cache", "pp", "pv", "tgt"))
    total = pv.float().sum().clamp_min(1.0)
    grads: list[torch.Tensor] = []
    for start in range(0, cache.batch_size, int(batch_size)):
        idx = torch.arange(start, min(start + int(batch_size), cache.batch_size))
        sub = cache.slice_batch(idx)
        h = sub.hidden_at_hook.detach().float().clone().requires_grad_(True)  # (B, S, d)
        with torch.enable_grad():
            logits = runner.forward_tail(h.to(sub.hidden_at_hook.dtype), sub, position_indices=pp.index_select(0, idx)).logits
            logits = logits.float()  # (B, k, V)
            targets = tgt.index_select(0, idx)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
            loss = (ce.reshape_as(targets) * pv.index_select(0, idx).float()).sum() / total
            (grad,) = torch.autograd.grad(loss, h)
        grads.append(grad[sub.content_mask.bool()])  # (n_content, d)
    return torch.cat(grads, dim=0)


def _attributed_atoms(bench: Bench, suite: str, train_pack: dict[str, Any], atoms: int = 0) -> torch.Tensor:
    """The task's atoms ``(m, d)`` ranked by the gradient of its training loss at the unedited model.

    ``m`` is ``equal_gain.span_atoms``, or ``atoms`` where an arm of experiment E8 gives one.
    """
    grad = task_loss_gradient(bench.runner, train_pack)
    top_m = int(atoms or bench.cfg["equal_gain"]["span_atoms"])
    return recruit_attributed_sae_atoms(bench.bg, bench.sae, grad, top_m=top_m)[1]


def gradient_directions(grad: torch.Tensor, m: int) -> torch.Tensor:
    r"""The ``m`` leading right singular vectors ``(m, d)`` of the gradients $G$ ``(n, d)``, without centering.

    They maximize $\sum_t \lVert P g_t \rVert^2$ over the orthogonal projections $P$ of rank $m$. Directions of
    vanishing singular value are left out, so that fewer than ``m`` remain if $G$ has a smaller rank.
    """
    _, s, vh = torch.linalg.svd(grad.double(), full_matrices=False)
    keep = int((s > 1e-6 * s[0]).sum())
    return vh[: min(int(m), keep)].float()


def _gradient_span(bench: Bench, suite: str, train_pack: dict[str, Any]) -> torch.Tensor:
    """The task's gradient directions ``(m, d)``: the gradient of ``span64_attr`` with no dictionary."""
    return gradient_directions(task_loss_gradient(bench.runner, train_pack), int(bench.cfg["equal_gain"]["span_atoms"]))


def principal_directions(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Principal directions $u_j$ of ``h`` ``(n, d)`` and the standard deviation $\sigma_j$ of $\langle h, u_j \rangle$,
    without the directions along which ``h`` does not vary; at most $\min(n - 1, d)$ remain."""
    x = h.double() - h.double().mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    spread = s / math.sqrt(max(1, x.shape[0] - 1))
    keep = spread > 1e-6 * spread[0]
    return vh[keep].float(), spread[keep].float()


def attributed_directions(directions: torch.Tensor, spread: torch.Tensor, grad: torch.Tensor, m: int) -> torch.Tensor:
    r"""The ``m`` directions ``(r, d)`` of largest $\frac{1}{\sigma_j + 1} \frac1n \sum_t |\langle g_t, u_j \rangle|$,
    the score of ``recruit_attributed_sae_atoms``, for the gradients ``grad`` ``(n, d)``."""
    score = (grad.float() @ directions.T).abs().mean(dim=0) / (spread + 1.0)  # (r,)
    return directions[torch.topk(score, k=min(int(m), directions.shape[0])).indices]


def random_directions(d: int, m: int, seed: int) -> torch.Tensor:
    """``m`` orthonormal directions ``(m, d)`` drawn from the rotation-invariant distribution, from ``seed``."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)  # apart from the read matrix's stream
    q, r = torch.linalg.qr(torch.randn(int(d), int(m), generator=generator, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).T.float()


def _pca_attributed(bench: Bench, suite: str, train_pack: dict[str, Any]) -> torch.Tensor:
    """The task's principal components ``(m, d)`` of the background, ranked as ``span64_attr`` ranks SAE atoms."""
    directions, spread = bench.background_components
    grad = task_loss_gradient(bench.runner, train_pack)
    return attributed_directions(directions, spread, grad, int(bench.cfg["equal_gain"]["span_atoms"]))


# A further span (experiment 5) needs an entry here and an ArmSpec that names it.
WRITE_BASES: dict[str, Callable[[Bench, str, dict[str, Any]], torch.Tensor]] = {
    "recruited": _recruited_atoms,
    "attributed": _attributed_atoms,
    "pca_attributed": _pca_attributed,
    "gradient": _gradient_span,
}


# ---------------------------------------------------------------------------
# Units on disk
# ---------------------------------------------------------------------------


def arm_settings(name: str) -> dict[str, Any]:
    """The fields of an arm as they enter a unit's fingerprint.

    ``preservation`` and ``atoms`` are left out where they are unset, so that units stored before the fields existed
    keep theirs. The stopped stream of protocol 11 takes its fingerprints from this function as well.
    """
    fields = dataclasses.asdict(ARMS[name])
    for later in ("preservation", "atoms"):
        if not fields[later]:
            del fields[later]
    return fields


def unit_header(cfg: dict[str, Any], u: Unit) -> dict[str, Any]:
    """Identity of a unit and the hash of every setting that determines its result.

    The commit is not part of the hash, because edits to unrelated tracked files during a campaign of hours would
    then discard finished units; every unit records it, and the analysis lists the code states it finds.
    """
    arm = {k: v for k, v in arm_settings(u.arm).items() if k not in ("every_seed", "suites")}
    settings = {
        "schema": UNIT_SCHEMA,
        "unit": dataclasses.asdict(u),
        "arm": arm,
        "suite": cfg[f"suite_{u.suite}"],
        "precision": bool(cfg["experiment"]["cpu_bf16"]),
        "use_wikitext": bool(cfg["experiment"]["use_wikitext"]),
        **{k: cfg[k] for k in ("model", "routing", "controls", "equal_gain")},
        **{k: cfg[k] for k in ("evaluation",) if k in cfg},  # absent from the stored units' settings
    }
    return {"unit": dataclasses.asdict(u), "fingerprint": config_hash(settings)}


def unit_status(cfg: dict[str, Any], u: Unit, out_dir: Path) -> str:
    """``"missing"``, ``"stale"`` (made under other settings) or ``"current"``."""
    path = out_dir / f"{u.stem}.json"
    if not path.exists() or (u.kind == "train" and not path.with_suffix(".pt").exists()):
        return "missing"
    stored = core._read_json_or_none(path) or {}
    return "current" if stored.get("fingerprint") == unit_header(cfg, u)["fingerprint"] else "stale"


def campaign_record(cfg: dict[str, Any], arms: Sequence[str], seeds: Sequence[int], **extra: Any) -> dict[str, Any]:
    config = {"experiment": EXPERIMENT, "model_id": cfg["model"]["model_id"], "arms": list(arms), "seeds": list(seeds), "cfg": cfg, **extra}
    return build_provenance(config, repo_root=REPO_ROOT)


def check_output_dir(cfg: dict[str, Any], out_dir: Path) -> None:
    """Refuse a folder that holds anything but this experiment on this model."""
    registered = core._resolve_repo_path(cfg["experiment"]["registered_run"]).resolve()
    if registered == out_dir.resolve() or registered in out_dir.resolve().parents:
        raise SystemExit(f"refusing to write into the registered run {registered}")
    if not out_dir.exists() or not any(out_dir.iterdir()):
        return
    stored = (read_provenance(out_dir) or {}).get("config") or {}
    if (stored.get("experiment"), stored.get("model_id")) != (EXPERIMENT, cfg["model"]["model_id"]):
        raise SystemExit(f"refusing to write into {out_dir}: it holds results of something else")


def check_no_overwrite(cfg: dict[str, Any], units: Sequence[Unit], out_dir: Path, *, resume: bool) -> None:
    done = [u for u in units if (out_dir / f"{u.stem}.json").exists()]
    if done and not resume:
        raise SystemExit(f"{out_dir} already holds {len(done)} of the {len(units)} units; pass --resume to continue")


def _save_module(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _restore_module(bench: Bench, u: Unit, graft: Any, out_dir: Path) -> None:
    """Append the trained module of a finished unit to its graft."""
    saved = torch.load(out_dir / f"{u.stem}.pt", map_location="cpu", weights_only=True)
    mod = bench.add_module(ARMS[u.arm], graft, saved["write_basis"], int(saved["module_seed"]))
    final = saved["snapshots"][max(saved["snapshots"])]
    with torch.no_grad():
        for name, p in mod.named_parameters():
            p.copy_(final[name])


# ---------------------------------------------------------------------------
# The campaign
# ---------------------------------------------------------------------------


def _run_train_unit(bench: Bench, u: Unit, graft: Any, train: dict[str, Any], match: dict[str, Any], test: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg, arm = bench.cfg, ARMS[u.arm]
    s_cfg, slot = cfg[f"suite_{u.suite}"], u.step - 1
    m_seed = module_seed(cfg, arm, u.suite, u.seed, u.step)
    basis = bench.write_basis(arm, u.suite, train, m_seed)
    mod = bench.add_module(arm, graft, basis, m_seed)
    read_init = hashlib.sha256(mod.V.detach().numpy().tobytes()).hexdigest() if hasattr(mod, "V") else None
    n_parameters = sum(int(p.numel()) for p in mod.parameters())
    rows: list[dict[str, Any]] = []
    states: dict[int, dict[str, torch.Tensor]] = {}

    def _snapshot(step: int, losses: list[float]) -> None:
        last3 = losses[-3:]
        rows.append({"step": step, "loss_last3": sum(last3) / len(last3), **bench.evaluate(graft, slot, match, test)})
        states[step] = {n: p.detach().clone() for n, p in mod.named_parameters()}

    preserved: list[float] = []
    extra_loss = None
    if arm.preservation:
        draw = torch.Generator(device="cpu").manual_seed(u.seed * 100 + u.step * 17 + 5)
        n_holdout, weight = bench.holdout["cache"].batch_size, float(cfg["equal_gain"]["preservation_weight"])

        def extra_loss() -> torch.Tensor:
            idx = torch.randperm(n_holdout, generator=draw)[: min(int(s_cfg["batch_size"]), n_holdout)]
            kl = bench.preservation_loss(graft, slot, idx)
            preserved.append(float(kl.item()))
            return weight * kl

    losses = train_with_snapshots(
        bench.runner,
        graft,
        slot,
        train,
        steps=int(s_cfg["steps_per_task"]),
        batch_size=int(s_cfg["batch_size"]),
        lr=learning_rate(cfg, arm, u.suite),
        seed=u.seed * 100 + u.step * 17,
        snapshot_steps=snapshot_steps(cfg, u.suite),
        on_snapshot=_snapshot,
        slow_param=mod.W_val if arm.slowed else None,
        slow_factor=slow_factor(int(cfg["equal_gain"]["span_atoms"]), bench.runner.d_model),
        extra_loss=extra_loss,
    )
    result = {"module_seed": m_seed, "read_init_sha256": read_init, "n_parameters": n_parameters, "losses": losses, "snapshots": rows}
    if arm.preservation:
        result["preservation_losses"] = preserved
    return result, {"module_seed": m_seed, "write_basis": basis, "snapshots": states}


def _run_routed_units(bench: Bench, units: Sequence[Unit], tasks: Sequence[Any], out_dir: Path) -> Iterator[tuple[Unit, dict[str, Any]]]:
    """Registered Suite C1 evaluation of the stored final modules, behind a router that grows task by task."""
    common, integrity, base0 = bench.routed_splits
    trains = [bench.prompt_pack(t.train, "c1", base_tail=False, tag=f"c1_t{i}_tr") for i, t in enumerate(tasks, start=1)]
    splits = dict(common)
    for i, t in enumerate(tasks, start=1):
        splits[f"t{i}_test"] = bench.prompt_pack(t.test, "c1", base_tail=True, tag=f"c1_t{i}_te")
    for u in units:
        core._reset_safe_eval(bench.safe_eval)
        router = bench.new_router()
        graft = bench.new_graft(ARMS[u.arm], "c1", router)

        def _add_task(step: int, _u: Unit = u, _r: HybridSAEKeyGate = router, _g: Any = graft) -> dict[str, float]:
            _r.register_task(core._gather_pred_h(trains[step - 1], bench.layer), bench.bg)
            _restore_module(bench, dataclasses.replace(_u, kind="train", step=step), _g, out_dir)
            return {}

        with attached(graft):
            res = core.run_six_task_continual_arm(
                u.arm,
                safe_eval=bench.safe_eval,
                task_ids=[t.task_id for t in tasks],
                splits=splits,
                base_integrity=integrity,
                base_step0_cache=base0,
                step_train_fn=_add_task,
                get_eval_handles_fn=lambda _g=graft: (_g, None, _g.num_active_parameters()),
            )
        yield u, {"routed": res}


def run_campaign(bench: Bench, streams: dict[int, Streams], units: Sequence[Unit], out_dir: Path) -> None:
    """Compute every unit that is not on disk under the current settings, one file per unit, written atomically."""
    cfg = bench.cfg
    code = {"git_commit": git_commit(REPO_ROOT), "code_diff_sha256": code_diff_sha256(REPO_ROOT), "num_threads": torch.get_num_threads()}
    current = {u for u in units if unit_status(cfg, u, out_dir) == "current"}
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

    for seed, suite in dict.fromkeys((u.seed, u.suite) for u in units):
        here = [u for u in units if (u.seed, u.suite) == (seed, suite)]
        train_units = [u for u in here if u.kind == "train"]
        last = max((u.step for u in train_units if u not in current), default=0)
        tasks = streams[seed].tasks(suite)
        if last:
            router = bench.new_router()
            grafts = {a: bench.new_graft(ARMS[a], suite, router) for a in dict.fromkeys(u.arm for u in train_units)}
        for step in range(1, last + 1):
            task = tasks[step - 1]
            train = bench.prompt_pack(task.train, suite, base_tail=False, tag=f"{suite}_t{step}_tr")
            router.register_task(core._gather_pred_h(train, bench.layer), bench.bg)
            at_step = [u for u in train_units if u.step == step]
            match = test = None
            for u in at_step:
                with attached(grafts[u.arm]) as graft:
                    if u in current:
                        _restore_module(bench, u, graft, out_dir)
                        continue
                    if match is None:
                        held_out = task.val if suite == "c1" else task.paraphrase_test
                        match = bench.prompt_pack(held_out, suite, base_tail=True, tag=f"{suite}_t{step}_ma")
                        test = bench.prompt_pack(task.test, suite, base_tail=True, tag=f"{suite}_t{step}_te")
                    core._reset_safe_eval(bench.safe_eval)
                    result, module = _run_train_unit(bench, u, graft, train, match, test)
                (out_dir / u.stem).parent.mkdir(parents=True, exist_ok=True)
                _save_module(out_dir / f"{u.stem}.pt", module)
                _store(u, result)
        routed = [u for u in here if u.kind == "routed" and u not in current]
        if routed:
            for u, result in _run_routed_units(bench, routed, tasks, out_dir):
                _store(u, result)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _cached_weights(repo_id: str) -> str:
    """Name a repository of the local Hugging Face cache that holds weight files, without opening them."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id, local_files_only=True))
    if not any(p.suffix in (".safetensors", ".npz") for p in path.rglob("*")):
        raise FileNotFoundError(f"no weight files for {repo_id} under {path}")
    return repo_id


def print_plan(cfg: dict[str, Any], units: Sequence[Unit], streams: dict[int, Streams], out_dir: Path) -> None:
    status = {u: unit_status(cfg, u, out_dir) for u in units}
    print(f"[{EXPERIMENT}] {cfg['experiment']['name']}, output {core._repo_rel_posix(out_dir)}")
    diff = differences_from_registered(cfg)
    print(f"  settings that differ from {cfg['experiment']['registered_config']}: {', '.join(diff) if diff else 'none'}")
    for suite in N_TASKS:
        print(f"  snapshots in {suite}: after steps {snapshot_steps(cfg, suite)}")
    for seed, s in streams.items():
        sizes = {suite: len(s.tasks(suite)) for suite in N_TASKS}
        moved = f"{sum(s.moved.values())} cases changed split ({', '.join(f'{k} {v}' for k, v in s.moved.items())})" if s.moved else "registered split"
        print(f"  seed {seed}: {sizes['c1']} + {sizes['c2']} tasks, no overlap between splits, {moved}")
    for arm in dict.fromkeys(u.arm for u in units):
        mine = [u for u in units if u.arm == arm and u.kind == "train"]
        seeds = sorted({u.seed for u in mine})
        print(f"  {arm:<18s} seeds {seeds}, {len(mine)} training units, {sum(u.arm == arm and u.kind == 'routed' for u in units)} routed evaluation")
    n = {k: sum(v == k for v in status.values()) for k in ("current", "stale", "missing")}
    print(f"  {len(units)} units: {n['current']} on disk, {n['stale']} from other settings (computed again), {n['missing']} missing")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", nargs="+", default=None, help="default: the arms of the config")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: the seeds of the config")
    ap.add_argument("--num-threads", type=int, default=DEFAULT_THREADS, help=f"at most {MAX_THREADS}")
    ap.add_argument("--suites", nargs="+", choices=tuple(N_TASKS), default=None, help="default: both suites")
    ap.add_argument("--output-root", default=None, help="write the units here instead of experiment.output_root")
    ap.add_argument("--resume", action="store_true", help="continue a campaign; units with the current fingerprint are kept")
    ap.add_argument("--dry-run", action="store_true", help="check settings, inputs and output folder and print the plan; loads no model")
    args = ap.parse_args(argv)
    if not (1 <= args.num_threads <= MAX_THREADS):
        raise SystemExit(f"--num-threads must lie between 1 and {MAX_THREADS}, got {args.num_threads}")

    cfg = load_config(args.config)
    exp = cfg["experiment"]
    exp["arms"] = list(dict.fromkeys(args.arms or exp["arms"]))
    seeds = list(dict.fromkeys(int(s) for s in (args.seeds or exp["seeds"])))
    check_config(cfg)
    registered_seed = int(cfg["equal_gain"]["registered_split_seed"])
    units = plan_units(exp["arms"], seeds, registered_seed, args.suites)
    out_dir = core._resolve_repo_path(args.output_root or exp["output_root"])
    check_output_dir(cfg, out_dir)
    if not args.dry_run:
        check_no_overwrite(cfg, units, out_dir, resume=args.resume)
    for repo in (cfg["model"]["model_id"], cfg["model"]["primary_sae"]["repo_id"]):
        print(f"[{EXPERIMENT}] found in the local cache: {_cached_weights(str(repo))}")
    stored = core._resolve_repo_path(exp["registered_run"]) / "runs" / f"c1_seed_{registered_seed}.json"
    if not stored.exists():
        raise SystemExit(f"the registered run needed for the reproduction check is missing: {stored}")

    suite_a = build_suite_a_dataset(seed=42, use_wikitext=bool(exp["use_wikitext"]))
    streams = {s: with_answer_openings(cfg, build_streams(suite_a, s, registered_seed)) for s in seeds}
    for s in streams.values():
        verify_p4_zero_leakage(suite_a, suite_c1=s.c1, suite_c2=s.c2, strict=True)
    print_plan(cfg, units, streams, out_dir)
    if args.dry_run:
        print(f"[{EXPERIMENT}] DRY RUN: no model loaded, nothing written")
        return

    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(int(exp["num_interop_threads"]))
    except RuntimeError:
        pass
    moved = {str(k): v.moved for k, v in streams.items()}
    write_provenance(out_dir, campaign_record(cfg, exp["arms"], seeds, cases_changed_split=moved, wikitext_source=suite_a.wikitext_source))
    mcfg = cfg["model"]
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
    run_campaign(Bench(cfg, runner, saes[int(mcfg["hook_layer"])], suite_a), streams, units, out_dir)
    print(f"[{EXPERIMENT}] done in {(time.perf_counter() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()

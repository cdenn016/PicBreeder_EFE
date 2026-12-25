"""Run every stage 3 re-run of ``docs/rerun-manifest_2026-12-09.md`` in dependency order, resumably.

One step at a time by default; ``--jobs N`` runs up to N steps at once, each only after all its
dependencies completed, under a CPU thread budget (``--thread-budget``) and never two steps whose
declared output folders overlap. Each step is one invocation of an existing experiment script
with the arguments that produced the manuscript item (the README commands without ``--resume``).
The script records what happened in a JSON state file, so rerunning the same command continues
where the last session stopped::

    python scripts/run_all_reruns.py --dry-run                      # plan, estimates, exact commands
    python scripts/run_all_reruns.py --device cpu                   # run everything locally
    python scripts/run_all_reruns.py --device cuda \\
        --state-file /content/drive/MyDrive/rerun/state.json \\
        --output-root /content/drive/MyDrive/rerun                  # Colab, persisted on Drive
    python scripts/run_all_reruns.py --status --state-file ...      # progress

Guarantees:

* **One commit.** The state file stores the git commit it was created at. A later session at
  another commit is refused (``--allow-commit-mismatch`` overrides and is recorded). A session with
  steps to run also refuses a working tree whose tracked files differ from ``HEAD`` (``--allow-dirty``),
  and every step records the files that differed when it started. A campaign in which no step has
  started yet is not bound to the commit and the settings of an earlier session.
* **One device.** The device, the processors (GPU model, CPU model and its instruction-set flags) and
  the PyTorch version are locked the same
  way (``--allow-device-change``). Papers 2 to 4 are CPU-only; with ``--device cuda`` only the
  Paper 1 steps run on CUDA, each step's device is recorded.
* **Determinism first.** Before any step, ``scripts/check_determinism.py`` runs on every device the
  pending steps use. Any repeat pass that differs from the first stops the run
  (``--allow-nondeterminism`` overrides and is recorded).
* **Fresh outputs.** A step whose output folders hold untracked files older than the campaign is
  refused, because several scripts silently reuse such files as caches (``--allow-stale-outputs``).
* **Step-level resume.** Completed steps are skipped. A step that was running when a session died
  reruns from scratch. Scripts that refuse to replace stored files are then told to replace them, but only
  when every file in the step's output folders was written by an earlier attempt of the step in this
  campaign. ``run_selector_ablated_ufr.py`` has no such option: every repeated attempt keeps its stored runs
  that match, and the script stops at one that does not.
  With ``--resume-interrupted`` the retry of an interrupted or failed step passes the script's own
  ``--resume``, which keeps the runs whose stored fingerprint matches; the others are replaced under the same
  condition on the output folders. The fingerprint includes the git
  commit in ``run_phase5_experiments.py``, ``run_selector_ablated_ufr.py``, ``run_factorial_ufr.py`` and
  Paper 3 Suites A and B. In Paper 2 phases 2, 3 and 5b it covers the configuration and in Paper 4 the
  configuration and the input files, but not the commit, so there a resume after a change of commit mixes
  code versions; the provenance check then names the step. All other scripts rerun from scratch, except that
  ``run_ufr_forgetting.py`` reuses the heroes it evolved under the same settings.
* **Reruns.** ``--rerun`` marks the named steps and every completed step that depends on them pending. Steps of
  another campaign that depend on them are not marked; the provenance check of that campaign reports them.
* **Persistence.** ``--output-root DIR`` keeps ``outputs/`` and ``llm_efe_picbreeder/outputs/``
  mirrored in ``DIR`` (Google Drive on Colab): restored into the checkout at start, mirrored after
  every step and every ``--sync-every-min`` minutes while a step runs, and not by a session that was
  refused before its first step, the determinism check included. The scripts keep writing to
  their repo-relative folders; symlinking those folders out of the checkout is not possible because
  several scripts refuse or fail on output paths that resolve outside the repository root.
* **Ten-seed folders.** Under a ten-seed preset every Paper 1 step that takes seeds, the stage 2 controls
  included, writes to its own ``*_10seed`` folder (``*_fresh10`` for ``fresh10``) or is refused; it never writes
  into the registered five-seed folders. The ten-seed configs of Papers 2 to 4 name ``*_10seed`` folders as well.
* **Dependencies of another campaign.** ``--deps-from-state`` accepts dependencies completed in another
  campaign's state file (the supplementary campaign, ``scripts/launch_supplementary.ps1``). If they ran at
  another commit or on another device or processor, the session prints a warning and is refused
  (``--allow-external-mismatch`` overrides and is recorded).
* **Provenance check.** After the steps, every completed step's output files are hashed into a
  per-step manifest, checked for files not written by that step (older than its start), for
  script-level provenance records at another commit, for uncommitted code, also in an earlier attempt whose files
  the step kept, and for steps that started before a step they depend on had ended, also when that step belongs to
  the campaign of ``--deps-from-state``; a summary is written beside the state file.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STATE_SCHEMA = 1
OUTPUT_TREES: tuple[str, ...] = ("outputs", "llm_efe_picbreeder/outputs")
PAPERS: tuple[str, ...] = ("shared", "p1", "p2", "p3", "p4")
SEED_PRESET_CHOICES: tuple[str, ...] = ("registered", "dev5", "fresh10", "dev5_plus_fresh5")
TEN_SEED_PRESETS_FOR_LLM: tuple[str, ...] = ("dev5_plus_fresh5",)
# Paper 1 ten-seed presets and the folder suffix each one writes to. ``Step.outputs_10seed`` and
# ``Step.args_10seed`` are spelled with ``_10seed``; ``fresh10`` substitutes its own suffix so the two
# ten-seed presets never share a folder with each other or with the five-seed (registered) runs.
TEN_SEED_SUFFIX_FOR_P1: dict[str, str] = {"dev5_plus_fresh5": "_10seed", "fresh10": "_fresh10"}
PRESET_SEED_MODES: tuple[str, ...] = ("preset", "preset_replaces_seeds")
# Seed mode of a step whose registered run takes no seeds and whose ten-seed run takes ``--seed-preset``:
# the preset reaches the command only under a Paper 1 ten-seed preset, so ``dev5`` keeps the registered command.
PRESET_TEN_SEED_ONLY = "preset_ten_seed_only"
EXIT_REFUSED = 2
EXIT_STEP_FAILED = 1
EXIT_PROVENANCE = 3
EXIT_INTERRUPTED = 130
POLL_S = 0.5  # how often the scheduler polls its running steps
# Wall-time estimate of p1x_factorial_ufr under Amendment 1 (2,000-generation fixed-target NEAT), from
# single-process measurements at 4 threads on the seed-256 hero (18 hidden nodes, 59 edges): see the note.
FACTORIAL_ESTIMATE_H = 5.0
FACTORIAL_ESTIMATE_UPPER_H = 7.0
FACTORIAL_ESTIMATE_NOTE = (
    "estimate: 369 s per 6,000-step SGD fit measured, 136 s per 2,000-generation growth NEAT run (10 s measured per "
    "150 generations, scaled), 267 s per growth-off NEAT run, 130 s per open-ended run and 10 s per metric "
    "evaluation from the smoke run; 120 SGD fits, 120 NEAT runs, 10 open-ended runs and 100 metric evaluations make "
    "20.0 worker-hours, 5.0 h on 4 workers; the upper bound allows 40% for contention and larger heroes"
)

P1 = "scripts"
LLM = "llm_efe_picbreeder/scripts"
LLM_OUT = "llm_efe_picbreeder/outputs"
LLM_CFG = "llm_efe_picbreeder/configs"
DEV5_ARGS: tuple[str, ...] = ("--seeds", "42", "137", "256", "512", "1024")


@dataclass(frozen=True)
class Step:
    """One invocation of an experiment script.

    ``seed_mode`` says how ``--seed-preset`` reaches the script: ``"none"`` (fixed seeds),
    ``"preset"`` (the script takes ``--seed-preset``), ``"preset_replaces_seeds"`` (as ``"preset"``,
    and the explicit ``DEV5_ARGS`` in ``args`` are dropped), ``"preset_ten_seed_only"`` (as ``"preset"``
    under a Paper 1 ten-seed preset, as ``"none"`` otherwise) or ``"config10"`` (LLM scripts: a 10-seed
    preset selects ``config_10seed`` through ``--config``).

    ``threads_pin`` is the CPU thread count the script uses when the command does not set one (its
    own default or hard-coded pin; worker processes times threads per worker). It only feeds the
    parallel scheduler's thread budget and never reaches the command.

    Paper 1 ten-seed runs (``TEN_SEED_SUFFIX_FOR_P1``): ``outputs_10seed`` replaces ``outputs`` and
    ``args_10seed`` (flags with their values) replaces the same flags in ``args``, so a ten-seed run
    reads and writes its own tree. A Paper 1 step with a preset seed mode and no ``outputs_10seed``
    refuses a ten-seed preset, as does any step with ``ten_seed_refusal`` set (the message says why).
    ``estimate_10seed_h`` is the ten-seed wall-time estimate shown in the plan. ``needs_10seed``, when
    set, replaces ``needs`` in a Paper 1 ten-seed run (:func:`step_needs`), for a step whose ten-seed run
    reads other steps' ten-seed outputs. ``required_seed_preset``, when set, is the only seed preset the
    step can run under. ``named_only``, when set, says why the step waits for something done by hand.

    :func:`select_steps` leaves out a step that cannot run under the seed preset, or that is
    ``named_only``, unless ``--only`` names it (:func:`left_out_reason`); :func:`build_command` then
    refuses the former with a message.
    """

    id: str
    paper: str
    title: str
    script: str | None = None
    args: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    estimate_h: float | None = None
    estimate_upper_h: float | None = None
    cuda_capable: bool = False
    thread_flag: str | None = None
    seed_mode: str = "none"
    config_10seed: str | None = None
    outputs_10seed: tuple[str, ...] | None = None
    control_args: tuple[str, ...] = ()
    control_only: bool = False
    resume_args: tuple[str, ...] = ()
    # Flags that make a script that reuses results by default start from scratch. They are passed on
    # every attempt except a ``--resume-interrupted`` retry.
    fresh_args: tuple[str, ...] = ()
    # Flags with which a script that refuses to replace its stored files runs again over those of an earlier
    # attempt, with ``resume_args`` over those that do not match. They are passed only when the output folders hold
    # nothing else (:func:`holds_only_own_files`).
    overwrite_args: tuple[str, ...] = ()
    needs_network: bool = False
    in_manifest: bool = True
    notes: str = ""
    raw_command: tuple[str, ...] | None = None
    threads_pin: int | None = None
    args_10seed: tuple[str, ...] = ()
    ten_seed_refusal: str | None = None
    estimate_10seed_h: float | None = None
    needs_10seed: tuple[str, ...] | None = None
    required_seed_preset: str | None = None
    named_only: str | None = None


def default_steps() -> list[Step]:
    """The manifest's steps in run order (dependencies always precede their dependents)."""
    p1 = dict(paper="p1", cuda_capable=True)
    steps = [
        # Shared artifacts: rebuilt before anything that reads them.
        Step("s0_phase0_gpt2", "shared", "Phase 0 sanity, GPT-2 tier (README command)",
             f"{LLM}/run_phase0_sanity.py", ("--tier", "gpt2", "--threads", "6"),
             outputs=(f"{LLM_OUT}/shared/phase0_sanity",), estimate_h=0.02, thread_flag="--threads",
             needs_network=True, notes="probes Hub access live; the estimate is a guess"),
        Step("s0_phase0_gemma3", "shared", "Phase 0 whitening and concept bank, Gemma-3-1B",
             f"{LLM}/run_phase0_sanity.py", ("--tier", "gemma3_1b", "--save-artifacts", "--threads", "6"),
             outputs=(f"{LLM_OUT}/shared/phase0_sanity_gemma3_1b",), estimate_h=0.05, thread_flag="--threads",
             needs_network=True, notes="probes Hub access live (gated Gemma needs HF_TOKEN)"),
        Step("s0_p3_phase0", "shared", "Paper 3 Phase 0 atom bank and splits",
             f"{LLM}/run_p3_phase0_sanity.py", (), outputs=(f"{LLM_OUT}/paper3/p3_phase0_sanity",),
             estimate_h=0.1, thread_flag="--num-threads"),
        Step("s0_p4_preflight", "shared", "Paper 4 preflight",
             f"{LLM}/run_p4_phase0_preflight.py", (), outputs=(f"{LLM_OUT}/paper4/p4_phase0_preflight",),
             estimate_h=0.01, notes="threads fixed at 8 in the script"),
        # Paper 1.
        Step("p1_hero_run", title="Hero run (input of UFR forgetting, Kumar, weight space, semantic stage 1)",
             script=f"{P1}/render_gallery.py", args=("--run-hero", "--run-dir", "outputs/paper1/hero_run"),
             outputs=("outputs/paper1/hero_run",), estimate_h=0.1, in_manifest=False,
             notes="not in the manifest; read by four manifest scripts and gitignored, so it must be rebuilt; estimate is a guess",
             **p1),
        Step("p1_ablations_legacy", title="2-seed 100-generation ablation (input of weight space and semantic stage 1)",
             script=f"{P1}/run_ablations.py",
             args=("--seeds", "42", "137", "--generations", "100", "--output-dir", "outputs/paper1/ablations"),
             outputs=("outputs/paper1/ablations",), estimate_h=0.2, thread_flag="--num-threads", in_manifest=False,
             notes="not in the manifest; run_weight_space_experiment.py reads outputs/paper1/ablations/runs/*_seed42; estimate is a guess",
             **p1),
        Step("p1_ablations", title="Table 1, five-regime ablation", script=f"{P1}/run_ablations.py",
             args=(*DEV5_ARGS, "--pop-size", "48", "--num-parents", "12", "--generations", "200",
                   "--num-threads", "3", "--output-dir", "outputs/paper1/ablations_5seed"),
             outputs=("outputs/paper1/ablations_5seed",), estimate_h=1.1, thread_flag="--num-threads",
             seed_mode="preset_replaces_seeds",
             control_args=("--regimes", "baseline_a_pixel_surprisal", "baseline_b_asal_knn", "baseline_c_no_replay",
                           "full_ensemble_replay", "full_rff_blr", "full_exact_gp", "baseline_b_asal_knn_jitter"),
             outputs_10seed=("outputs/paper1/ablations_10seed",), args_10seed=("--output-dir", "outputs/paper1/ablations_10seed"),
             estimate_10seed_h=1.7,
             notes="--with-controls adds the full_exact_gp (RFF versus exact GP) and B-jitter regimes; "
                   "ten-seed estimate: 0.58 h measured for 25 runs, 70 runs with controls, exact-GP cost not measured",
             **p1),
        Step("p1_phase10_ablation", title="Table 5, orthogonal ablation", script=f"{P1}/run_phase10_ablation.py",
             args=(*DEV5_ARGS, "--generations", "200", "--num-threads", "3",
                   "--output-dir", "outputs/paper1/phase10_ablation_5seed", "--force-reval"),
             outputs=("outputs/paper1/phase10_ablation_5seed",), estimate_h=1.0, thread_flag="--num-threads",
             seed_mode="preset_replaces_seeds", notes="--heldout-views 4 is on by default",
             outputs_10seed=("outputs/paper1/phase10_ablation_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/phase10_ablation_10seed"), estimate_10seed_h=1.25, **p1),
        Step("p1_branching_500", title="Table 6, scaling 500 generations", script=f"{P1}/run_branching_efe.py",
             args=("--generations", "500", "--render-size", "112", "--pop-size", "48", "--num-parents", "12",
                   "--seed", "42", "--output-dir", "outputs/paper1/phase10_branching_500"),
             outputs=("outputs/paper1/phase10_branching_500",), estimate_h=0.14, thread_flag="--threads", **p1),
        Step("p1_branching_1000", title="Table 6, scaling 1,000 generations (ViT-B/16)", script=f"{P1}/run_branching_efe.py",
             args=("--config", "configs/semantic_branching_vitb16.yaml", "--generations", "1000",
                   "--output-dir", "outputs/paper1/phase10_branching_vitb16_1000"),
             outputs=("outputs/paper1/phase10_branching_vitb16_1000",), estimate_h=0.78, thread_flag="--threads", **p1),
        Step("p1_branching_2000", title="Table 6, scaling 2,000 generations (ViT-B/16)", script=f"{P1}/run_branching_efe.py",
             args=("--config", "configs/semantic_branching_vitb16.yaml", "--generations", "2000",
                   "--output-dir", "outputs/paper1/phase10_branching_vitb16_2000"),
             outputs=("outputs/paper1/phase10_branching_vitb16_2000",), estimate_h=0.96, thread_flag="--threads", **p1),
        Step("p1_cascading", title="Table 7, cascading vs. flat", script=f"{P1}/run_cascading_exaptation.py",
             args=(*DEV5_ARGS, "--num-threads", "3", "--archive-rank-by", "u_detail_eot", "--archive-dedup-cos", "0.995",
                   "--output-dir", "outputs/paper1/phase12_cascading_5seed"),
             outputs=("outputs/paper1/phase12_cascading_5seed",), estimate_h=1.2, thread_flag="--num-threads",
             seed_mode="preset_replaces_seeds", control_args=("--flat-matched-injection",),
             outputs_10seed=("outputs/paper1/phase12_cascading_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/phase12_cascading_10seed"), estimate_10seed_h=2.5,
             notes="--heldout-critic-model needs an author-chosen checkpoint: pass it with --extra-args; "
                   "ten-seed estimate includes --flat-matched-injection (a third arm per seed)", **p1),
        Step("p1_ufr_forgetting", title="Table A4, UFR forgetting", script=f"{P1}/run_ufr_forgetting.py",
             needs=("p1_hero_run",), outputs=("outputs/paper1/ufr_forgetting",), estimate_h=0.25, seed_mode="preset",
             outputs_10seed=("outputs/paper1/ufr_forgetting_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/ufr_forgetting_10seed"), estimate_10seed_h=1.2,
             notes="default seeds 42 137 256 (hard-coded three); seed 42 reads outputs/paper1/hero_run, other seeds evolve "
                   "heroes under <output-dir>/runs (ten-seed: outputs/paper1/ufr_forgetting_10seed/runs)", **p1),
        Step("p1_semantic_emergence", title="Table A5, semantic emergence", script=f"{P1}/run_semantic_emergence.py",
             args=(*DEV5_ARGS, "--pop-size", "48", "--num-parents", "12", "--generations", "100", "--render-size", "112",
                   "--jitter-views", "1", "--num-threads", "3", "--output-dir", "outputs/paper1/semantic_emergence_5seed"),
             needs=("p1_hero_run", "p1_ablations_legacy", "p1_ufr_forgetting"),
             outputs=("outputs/paper1/semantic_emergence_5seed",), estimate_h=0.8, thread_flag="--num-threads",
             seed_mode="preset_replaces_seeds", outputs_10seed=("outputs/paper1/semantic_emergence_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/semantic_emergence_10seed"), estimate_10seed_h=1.0,
             notes="Stage 1 audits fixed hero_run, ablations and ufr_forgetting (five-seed tree) checkpoints, "
                   "also in a ten-seed run", **p1),
        Step("p1_exaptation_bursts", title="Table A7, isolated exaptation bursts", script=f"{P1}/run_exaptation_bursts.py",
             args=("--no-resume",), needs=("p1_branching_2000",), outputs=("outputs/paper1/phase11_exaptation",),
             estimate_h=0.5, notes="reads phase10_branching_vitb16_2000/checkpoints/gen_1999.pt", **p1),
        Step("p1_picbreeder_basis", title="Picbreeder-basis branching", script=f"{P1}/run_picbreeder_basis_branching.py",
             args=("--no-resume",), needs=("p1_branching_1000", "p1_exaptation_bursts"),
             outputs=("outputs/paper1/phase12_picbreeder_basis",), estimate_h=0.55, thread_flag="--threads", **p1),
        Step("p1_kumar", title="Table 2, Kumar alignment", script=f"{P1}/run_kumar_alignment.py",
             needs=("p1_hero_run", "p1_ufr_forgetting"), outputs=("outputs/paper1/kumar_alignment",), estimate_h=0.03,
             seed_mode="preset", outputs_10seed=("outputs/paper1/kumar_alignment_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/kumar_alignment_10seed",
                          "--ufr-runs-dir", "outputs/paper1/ufr_forgetting_10seed/runs"), estimate_10seed_h=0.4,
             notes="default seeds 42 137 256; 6 worker processes x 2 threads on CPU; seeds other than 42 read "
                   "the p1_ufr_forgetting heroes (ten-seed: outputs/paper1/ufr_forgetting_10seed/runs)", **p1),
        Step("p1_object_ufr", title="Table 3, object UFR", script=f"{P1}/run_object_ufr_showdown.py",
             needs=("p1_exaptation_bursts",), outputs=("outputs/paper1/phase12_object_ufr",), estimate_h=0.03, **p1),
        Step("p1_weight_space", title="Table A3, weight space", script=f"{P1}/run_weight_space_experiment.py",
             needs=("p1_hero_run", "p1_ablations_legacy"), outputs=("outputs/paper1/weight_space",), estimate_h=0.03,
             seed_mode="preset_ten_seed_only", needs_10seed=("p1_hero_run", "p1_ufr_forgetting", "p1_ablations"),
             outputs_10seed=("outputs/paper1/weight_space_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/weight_space_10seed",
                          "--ufr-runs-dir", "outputs/paper1/ufr_forgetting_10seed/runs",
                          "--ablation-runs-dir", "outputs/paper1/ablations_10seed/runs"), estimate_10seed_h=0.6,
             notes="registered: one hero (outputs/paper1/hero_run gen 199) and the seed-42 legacy ablation genomes; a ten-seed "
                   "preset runs the multi-seed mode on the ten p1_ufr_forgetting heroes at gen_0149 and the Table 1 "
                   "ablation winners, twins toward 40 dB; ten-seed estimate: 0.058 h recorded for one hero, times ten",
             **p1),
        Step("p1_phase5", title="Lens and jitter ablation", script=f"{P1}/run_phase5_experiments.py",
             args=("--seed", "42", "--pop-size", "48", "--num-parents", "12", "--generations", "100"),
             outputs=("outputs/paper1/phase5",), estimate_h=0.25, resume_args=("--resume",), seed_mode="preset_replaces_seeds",
             outputs_10seed=("outputs/paper1/phase5_10seed",), args_10seed=("--output-dir", "outputs/paper1/phase5_10seed"),
             estimate_10seed_h=0.5,
             notes="registered: single seed 42; a seed preset runs every seed into <output-dir>/seed<seed>/ and "
                   "writes summary_multiseed.json", **p1),
        Step("p1_sanity_checks", title="Table A1, observer sanity checks", script=f"{P1}/run_sanity_checks.py",
             args=("--save-dir", "outputs/paper1/sanity_checks"), outputs=("outputs/paper1/sanity_checks",), estimate_h=0.02,
             notes="fixed seed 0, no seed preset; exits 1 when a check fails (a result: the report is still written); "
                   "estimate is a guess (64 probe images, two observers, 20 updates each)", **p1),
        Step("p1_rff_vs_exact_gp", title="RFF-BLR versus exact-GP posterior variance (N = 200 to 2,400)",
             script=f"{P1}/run_r2_verify_p1.py",
             args=("--stage", "block3", "--ablation-runs-dir", "outputs/paper1/ablations_5seed/runs",
                   "--output-dir", "outputs/paper1/rff_vs_exact_gp", "--num-threads", "6"),
             needs=("p1_ablations",), outputs=("outputs/paper1/rff_vs_exact_gp",), estimate_h=0.1, thread_flag="--num-threads",
             ten_seed_refusal="block 3 analyzes the single seed-42 archive against four fixed held-out seeds, so a "
                              "ten-seed preset only repeats the registered result (the 2026-12-12 supplementary "
                              "output rff_vs_exact_gp_10seed equals it except for the source path and wall time)",
             # Written by that campaign, whose state file can still be checked; no new run writes it.
             outputs_10seed=("outputs/paper1/rff_vs_exact_gp_10seed",),
             notes="block 3 of run_r2_verify_p1.py on the Table 1 full_rff_blr runs (seed 42 archive, seeds 137 256 512 "
                   "1024 held out); the manuscript's N = 200 to 2,400 RFF-to-GP variance ratios; estimate is a guess",
             cuda_capable=False, paper="p1"),
        Step("p1c_selector_ablated_ufr", title="Stage 2 control: selector-ablated UFR", script=f"{P1}/run_selector_ablated_ufr.py",
             outputs=("outputs/paper1/selector_ablated_ufr",), thread_flag="--num-threads", seed_mode="preset",
             outputs_10seed=("outputs/paper1/selector_ablated_ufr_10seed",),
             args_10seed=("--output-dir", "outputs/paper1/selector_ablated_ufr_10seed"),
             control_only=True, resume_args=("--resume",), overwrite_args=("--resume",),
             notes="cost not measured; the script keeps the runs that match and never replaces one, so every repeated "
                   "attempt resumes; the ten-seed run of December 2026 lies in outputs/paper1/selector_ablated_ufr", **p1),
        Step("p1c_exaptation_budget_matched", title="Stage 2 control: budget-matched exaptation controls",
             script=f"{P1}/run_exaptation_bursts.py", args=("--budget-matched-controls",), needs=("p1_branching_2000",),
             outputs=("outputs/paper1/phase11_exaptation/budget_matched",), seed_mode="preset", control_only=True,
             # The script adds the folder budget_matched to its --output-dir.
             outputs_10seed=("outputs/paper1/phase11_exaptation_10seed/budget_matched",),
             args_10seed=("--output-dir", "outputs/paper1/phase11_exaptation_10seed"),
             fresh_args=("--no-resume",),
             notes="cost not measured; possibly thousands of generations. The script reuses runs whose provenance "
                   "(commit included) matches unless --no-resume is given, so fresh attempts pass it. The ten-seed run "
                   "of December 2026 lies in outputs/paper1/phase11_exaptation/budget_matched", **p1),
        Step("p1x_factorial_ufr", "p1", "Factored-representation ingredient factorial (pre-registration 2026-12-11)",
             f"{P1}/run_factorial_ufr.py",
             ("--targets-runs-dir", "outputs/paper1/ufr_forgetting_10seed/runs", "--hero42-run-dir", "outputs/paper1/hero_run",
              "--seed-preset", "dev5_plus_fresh5", "--output-dir", "outputs/paper1/factorial_ufr",
              "--pilot-json", "outputs/paper1/factorial_ufr_pilot/pilot.json",
              "--neat-tuning-json", "outputs/paper1/factorial_ufr_tuning/tuning.json",
              "--workers", "4", "--threads-per-worker", "4"),
             needs=("p1_hero_run", "p1_ufr_forgetting", "p1_kumar"), outputs=("outputs/paper1/factorial_ufr",),
             estimate_h=FACTORIAL_ESTIMATE_H, estimate_upper_h=FACTORIAL_ESTIMATE_UPPER_H, resume_args=("--resume",),
             required_seed_preset="dev5_plus_fresh5",
             named_only="needs a tuning run and a pilot with verdict use_bar, both made by hand; the script refuses without them",
             notes="targets are the ten-seed heroes of outputs/paper1/ufr_forgetting_10seed (docs/prereg-factored-"
                   "representation-factorial_2026-12-11.md); H4 reads kumar_alignment_10seed, kumar_alignment and "
                   "phase12_object_ufr when present; the NEAT tuning run (Amendment 2) into outputs/paper1/factorial_ufr_tuning "
                   "and then the fit-only pilot (Amendment 1) into outputs/paper1/factorial_ufr_pilot with verdict use_bar "
                   "must have been run by hand, or the script refuses; 4 worker processes x 4 threads; "
                   + FACTORIAL_ESTIMATE_NOTE),
        # Paper 2 (CPU-only).
        Step("p2_phase1", "p2", "Track 1 (Table 1)", f"{LLM}/run_phase1_track1_ufr.py", ("--force-extract",),
             outputs=(f"{LLM_OUT}/paper2/phase1_track1",), estimate_h=0.65, seed_mode="config10",
             config_10seed=f"{LLM_CFG}/tier1_gemma3_1b_track1_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper2/phase1_track1_10seed",),
             control_args=("--matched-adaptation",), estimate_10seed_h=3.0,
             notes="ten-seed estimate: 0.84 h measured for five seeds, doubled, plus a guessed 1.3 h for the "
                   "matched-adaptation sweep (--with-controls), which is not measured; the H4 verdict is scored by "
                   "llm_efe_picbreeder.diagnostics.h4_gates"),
        Step("p2_phase2", "p2", "Observer ablation (Table 3)", f"{LLM}/run_phase2_observer_ablation.py",
             needs=("s0_phase0_gemma3",), outputs=(f"{LLM_OUT}/paper2/phase2_observer",), estimate_h=4.8, seed_mode="config10",
             config_10seed=f"{LLM_CFG}/phase2_observer_ablation_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper2/phase2_observer_10seed",),
             resume_args=("--resume",), notes="--resume reuses a run only when its config fingerprint matches"),
        Step("p2_phase3", "p2", "SAE and EoT ablation (Table 4)", f"{LLM}/run_phase3_sae_eot_ablation.py",
             needs=("s0_phase0_gemma3",), outputs=(f"{LLM_OUT}/paper2/phase3_sae_eot",), estimate_h=4.3, seed_mode="config10",
             config_10seed=f"{LLM_CFG}/phase3_sae_eot_ablation_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper2/phase3_sae_eot_10seed",),
             control_args=("--export-blind-audit",), resume_args=("--resume",),
             notes="Fixed Single-Concept targets are SAE feature ids (fixed_single_concept_target_sae_ids); "
                   "--resume reuses a run only when its config fingerprint matches"),
        Step("p2_phase3b", "p2", "Deepity cure (Table 5)", f"{LLM}/run_phase3b_deepity_cure.py",
             needs=("s0_phase0_gemma3",), outputs=(f"{LLM_OUT}/paper2/phase3b_deepity_cure",), estimate_h=1.6, seed_mode="config10",
             config_10seed=f"{LLM_CFG}/phase3b_deepity_cure_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper2/phase3b_deepity_cure_10seed",),
             control_args=("--with-factorial", "--with-no-eot", "--export-blind-audit"),
             notes="--import-blind-ratings needs filled rater CSVs and is not automated"),
        Step("p2_phase5b", "p2", "Tier 2 and horizon (Table 8)", f"{LLM}/run_phase5b_tier2_and_horizon.py",
             needs=("s0_phase0_gemma3",), outputs=(f"{LLM_OUT}/paper2/phase5b_tier2_and_horizon",), estimate_h=2.1,
             resume_args=("--resume",),
             seed_mode="config10", config_10seed=f"{LLM_CFG}/phase5b_tier2_and_horizon_10seed.yaml",
             outputs_10seed=(f"{LLM_OUT}/paper2/phase5b_tier2_and_horizon_10seed",
                             f"{LLM_OUT}/paper2/phase5b_tier2_and_horizon/runs/gemma2_2b_shared_prep.pt"),
             control_args=("--export-blind-audit",)),
        Step("p2_phase6", "p2", "Track 2B DSL (Appendix C)", f"{LLM}/run_phase6_track2b_dsl.py",
             needs=("s0_phase0_gemma3",), outputs=(f"{LLM_OUT}/paper2/phase6_track2b_dsl",), estimate_h=1.4, seed_mode="config10",
             config_10seed=f"{LLM_CFG}/phase6_track2b_dsl_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper2/phase6_track2b_dsl_10seed",)),
        Step("p2_phase7", "p2", "Track 3 shared bridge (Table 7)", f"{LLM}/run_phase7_shared_bridge.py", ("--force-reextract",),
             needs=("s0_phase0_gemma3", "p2_phase3b"), outputs=(f"{LLM_OUT}/paper2/phase7_shared_bridge",), estimate_h=0.15,
             seed_mode="config10", config_10seed=f"{LLM_CFG}/phase7_shared_bridge_10seed.yaml",
             outputs_10seed=(f"{LLM_OUT}/paper2/phase7_shared_bridge_10seed",), control_args=("--matched-adaptation",),
             notes="reads phase3b_deepity_cure/runs"),
        # Paper 3 (CPU-only).
        Step("p3_suite_a_gemma3", "p3", "Suite A, Gemma-3-1B", f"{LLM}/run_p3_suite_a_gemma3.py",
             needs=("s0_p3_phase0",), outputs=(f"{LLM_OUT}/paper3/p3_suite_a_gemma3_1b",), estimate_h=5.1, estimate_upper_h=7.9,
             thread_flag="--num-threads", seed_mode="config10", config_10seed=f"{LLM_CFG}/p3_gemma3_1b_full_10seed.yaml",
             outputs_10seed=(f"{LLM_OUT}/paper3/p3_suite_a_gemma3_1b_10seed",),
             control_args=("--pareto-sweep", "--val-early-stop-all", "--dataset-seed-follows-run-seed"),
             resume_args=("--resume",), overwrite_args=("--overwrite-stored",),
             notes="reads p3_phase0_sanity/gemma3_1b_artifacts.pt"),
        Step("p3_suite_b_gemma3", "p3", "Suite B1/B2, Gemma-3-1B", f"{LLM}/run_p3_suite_b_gemma3.py",
             needs=("s0_p3_phase0", "p3_suite_a_gemma3"), outputs=(f"{LLM_OUT}/paper3/p3_suite_b_gemma3_1b",),
             estimate_h=11.0, thread_flag="--num-threads", seed_mode="config10",
             config_10seed=f"{LLM_CFG}/p3_gemma3_1b_full_10seed.yaml",
             outputs_10seed=(f"{LLM_OUT}/paper3/p3_suite_b_gemma3_1b_10seed",),
             control_args=("--pareto-sweep", "--val-early-stop-all", "--dataset-seed-follows-run-seed"),
             resume_args=("--resume",), overwrite_args=("--overwrite-stored",),
             notes="warm-starts from p3_suite_a_gemma3_1b/checkpoints; estimate is an upper bound"),
        Step("p3_suite_a_gemma2", "p3", "Suite A, Gemma-2-2B", f"{LLM}/run_p3_suite_a_gemma2.py",
             needs=("s0_p3_phase0",), outputs=(f"{LLM_OUT}/paper3/p3_suite_a_gemma2_2b",), estimate_h=4.0, estimate_upper_h=6.0,
             thread_flag="--num-threads", seed_mode="config10", config_10seed=f"{LLM_CFG}/p3_gemma2_2b_full_10seed.yaml",
             outputs_10seed=(f"{LLM_OUT}/paper3/p3_suite_a_gemma2_2b_10seed",),
             control_args=("--pareto-sweep", "--val-early-stop-all", "--dataset-seed-follows-run-seed"),
             resume_args=("--resume",), overwrite_args=("--overwrite-stored",),
             notes="reads p3_phase0_sanity/gemma2_2b_artifacts.pt"),
        Step("p3_suite_b_gemma2", "p3", "Suite B1/B2, Gemma-2-2B", f"{LLM}/run_p3_suite_b_gemma2.py",
             needs=("s0_p3_phase0", "p3_suite_a_gemma2"), outputs=(f"{LLM_OUT}/paper3/p3_suite_b_gemma2_2b",),
             estimate_h=10.7, thread_flag="--num-threads", seed_mode="config10",
             config_10seed=f"{LLM_CFG}/p3_gemma2_2b_full_10seed.yaml",
             outputs_10seed=(f"{LLM_OUT}/paper3/p3_suite_b_gemma2_2b_10seed",),
             control_args=("--pareto-sweep", "--val-early-stop-all", "--dataset-seed-follows-run-seed"),
             resume_args=("--resume",), overwrite_args=("--overwrite-stored",),
             notes="warm-starts from p3_suite_a_gemma2_2b/checkpoints; estimate is an upper bound"),
        # Paper 4 (CPU-only).
        Step("p4_gemma3", "p4", "Suites C1 to C3, Gemma-3-1B", f"{LLM}/run_p4_all_gemma3.py",
             needs=("s0_p3_phase0", "s0_p4_preflight", "p3_suite_b_gemma3"), outputs=(f"{LLM_OUT}/paper4/p4_gemma3_1b",),
             estimate_h=10.2, thread_flag="--num-threads", seed_mode="config10",
             config_10seed=f"{LLM_CFG}/p4_gemma3_1b_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper4/p4_gemma3_1b_10seed",),
             control_args=("--controls",), resume_args=("--resume",), overwrite_args=("--overwrite",),
             notes="config reads p3_suite_b_runs_dir, p3_phase0_artifacts and preflight_dir; stops before a stored seed file is replaced"),
        Step("p4_gemma2", "p4", "Suites C1 to C3, Gemma-2-2B", f"{LLM}/run_p4_all_gemma2.py",
             needs=("s0_p3_phase0", "s0_p4_preflight", "p3_suite_b_gemma2"), outputs=(f"{LLM_OUT}/paper4/p4_gemma2_2b",),
             estimate_h=11.0, thread_flag="--num-threads", seed_mode="config10",
             config_10seed=f"{LLM_CFG}/p4_gemma2_2b_10seed.yaml", outputs_10seed=(f"{LLM_OUT}/paper4/p4_gemma2_2b_10seed",),
             control_args=("--controls",), resume_args=("--resume",), overwrite_args=("--overwrite",),
             notes="config reads p3_suite_b_runs_dir, p3_phase0_artifacts and preflight_dir; stops before a stored seed file is replaced"),
    ]
    return [dataclasses.replace(s, threads_pin=KNOWN_THREAD_PINS[s.id]) if s.id in KNOWN_THREAD_PINS else s for s in steps]


# Threads a script uses when its command sets none (read from each script's defaults; used only by the
# parallel scheduler). Steps absent here and without a thread value in their command count as
# --threads if given, else UNKNOWN_STEP_THREADS. Unknown: run_branching_efe.py (--threads defaults to
# PyTorch's own choice), render_gallery.py, run_ufr_forgetting.py, run_exaptation_bursts.py,
# run_weight_space_experiment.py and run_phase5_experiments.py pin nothing themselves.
KNOWN_THREAD_PINS: dict[str, int] = {
    "s0_p3_phase0": 6,  # --num-threads default: YAML experiment.num_threads (6)
    "s0_p4_preflight": 8,  # hard-coded 8
    "p1_ablations_legacy": 3,  # --num-threads default 3
    "p1_picbreeder_basis": 4,  # --threads default 4
    "p1_kumar": 12,  # 6 worker processes x 2 threads on CPU
    "p1_object_ufr": 4,  # 4 threads split over its workers
    "p1c_selector_ablated_ufr": 4,  # --num-threads default 4
    "p1x_factorial_ufr": 16,  # --workers 4 x --threads-per-worker 4
    # LLM scripts: YAML experiment.num_threads (6).
    "p2_phase1": 6, "p2_phase2": 6, "p2_phase3": 6, "p2_phase3b": 6, "p2_phase5b": 6, "p2_phase6": 6, "p2_phase7": 6,
    "p3_suite_a_gemma3": 6, "p3_suite_b_gemma3": 6, "p3_suite_a_gemma2": 6, "p3_suite_b_gemma2": 6,
    "p4_gemma3": 6, "p4_gemma2": 6,
}
UNKNOWN_STEP_THREADS = 4


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    """Settings that shape every step command; locked in the state file."""

    device: str = "cpu"
    threads: int | None = None
    seed_preset: str = "registered"
    with_controls: bool = False
    extra_args: tuple[tuple[str, tuple[str, ...]], ...] = ()
    python: str = sys.executable
    deterministic_warn_only: bool = False

    def locked_settings(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "threads": self.threads,
            "seed_preset": self.seed_preset,
            "with_controls": self.with_controls,
            "extra_args": {k: list(v) for k, v in self.extra_args},
            "deterministic_warn_only": self.deterministic_warn_only,
        }


def validate_dag(steps: Sequence[Step]) -> None:
    """Raise unless ids are unique, every dependency exists, and every dependency precedes its step."""
    seen: set[str] = set()
    ids = [s.id for s in steps]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate step ids: {dupes}")
    known = set(ids)
    for s in steps:
        for d in (*s.needs, *(s.needs_10seed or ())):
            if d not in known:
                raise ValueError(f"step {s.id} needs unknown step {d}")
            if d not in seen:
                raise ValueError(f"step {s.id} needs {d}, which does not precede it (cycle or bad order)")
        seen.add(s.id)


def left_out_reason(step: Step, seed_preset: str) -> str | None:
    """Why ``step`` runs only when ``--only`` names it under ``seed_preset``; ``None`` for a step selected like any other."""
    if step.required_seed_preset and step.required_seed_preset != seed_preset:
        return f"runs only under --seed-preset {step.required_seed_preset}"
    if step.ten_seed_refusal and seed_preset in TEN_SEED_SUFFIX_FOR_P1:
        return f"no ten-seed run: {step.ten_seed_refusal}"
    return step.named_only


def select_steps(
    steps: Sequence[Step],
    *,
    papers: Iterable[str] | None = None,
    only: Iterable[str] | None = None,
    skip: Iterable[str] | None = None,
    with_controls: bool = False,
    seed_preset: str = "registered",
) -> list[Step]:
    """Filter the step list, keeping manifest order.

    A step with a :func:`left_out_reason` under ``seed_preset`` is kept only when ``--only`` names it (and
    :func:`build_command` then refuses the campaign if the step cannot run under that preset).
    """
    known = {s.id for s in steps}
    for name, ids in (("--only", only), ("--skip", skip)):
        unknown = sorted(set(ids or ()) - known)
        if unknown:
            raise ValueError(f"{name}: unknown step ids {unknown}")
    paper_set = set(papers) if papers else None
    only_set = set(only) if only else None
    skip_set = set(skip or ())
    out: list[Step] = []
    for s in steps:
        if s.control_only and not with_controls and not (only_set and s.id in only_set):
            continue
        if left_out_reason(s, seed_preset) and not (only_set and s.id in only_set):
            continue
        if paper_set is not None and s.paper not in paper_set:
            continue
        if only_set is not None and s.id not in only_set:
            continue
        if s.id in skip_set:
            continue
        out.append(s)
    return out


def effective_device(step: Step, cfg: RunConfig) -> str:
    """CUDA only for CUDA-capable steps on a CUDA run; everything else on CPU."""
    return "cuda" if (cfg.device == "cuda" and step.cuda_capable) else "cpu"


def _drop_flag_with_values(args: list[str], flag: str) -> list[str]:
    """Remove ``flag`` and the values that follow it (up to the next ``--option``)."""
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                i += 1
            continue
        out.append(args[i])
        i += 1
    return out


def p1_ten_seed_suffix(step: Step, cfg: RunConfig) -> str | None:
    """Folder suffix of a Paper 1 ten-seed run of ``step`` under ``cfg``, or ``None`` when not ten-seed.

    Never refuses: the folders of all steps are listed while one of them runs (:func:`owned_exclusions`).
    :func:`check_ten_seed` refuses the step that is to run.
    """
    if step.paper != "p1" or step.seed_mode == "config10" or step.raw_command is not None or not step.outputs_10seed:
        return None
    return TEN_SEED_SUFFIX_FOR_P1.get(cfg.seed_preset)


def check_ten_seed(step: Step, cfg: RunConfig) -> None:
    """Raise ``ValueError`` when the preset is a ten-seed preset and the Paper 1 step cannot run it without
    writing into its registered folders (``ten_seed_refusal``, or a preset seed mode with no ``outputs_10seed``).
    """
    if cfg.seed_preset not in TEN_SEED_SUFFIX_FOR_P1 or step.paper != "p1" or step.seed_mode == "config10":
        return
    if step.ten_seed_refusal:
        raise ValueError(f"{step.id}: no ten-seed run: {step.ten_seed_refusal}")
    if step.seed_mode in PRESET_SEED_MODES and not step.outputs_10seed:
        raise ValueError(f"{step.id}: no ten-seed output folder, so a {cfg.seed_preset!r} run would write into "
                         f"the registered folders {step.outputs}")


def step_needs(step: Step, cfg: RunConfig) -> tuple[str, ...]:
    """Dependencies of ``step`` under ``cfg``: ``needs_10seed`` in a Paper 1 ten-seed run, else ``needs``."""
    if step.needs_10seed is not None and p1_ten_seed_suffix(step, cfg) is not None:
        return step.needs_10seed
    return step.needs


def steps_to_rerun(ids: Iterable[str], steps: Sequence[Step], cfg: RunConfig) -> list[str]:
    """``ids`` and every step that depends on one of them, directly or through other steps, in run order."""
    known = {s.id for s in steps}
    unknown = sorted(set(ids) - known)
    if unknown:
        raise ValueError(f"--rerun: unknown step ids {unknown}")
    out = set(ids)
    for s in steps:  # dependencies precede their dependents
        if out & set(step_needs(s, cfg)):
            out.add(s.id)
    return [s.id for s in steps if s.id in out]


def _ten_seed_paths(items: Iterable[str], suffix: str) -> tuple[str, ...]:
    return tuple(x.replace("_10seed", suffix) for x in items)


def step_outputs(step: Step, cfg: RunConfig) -> tuple[str, ...]:
    if step.seed_mode == "config10" and cfg.seed_preset in TEN_SEED_PRESETS_FOR_LLM and step.outputs_10seed:
        return step.outputs_10seed
    suffix = p1_ten_seed_suffix(step, cfg)
    if suffix is not None and step.outputs_10seed:
        return _ten_seed_paths(step.outputs_10seed, suffix)
    return step.outputs


def build_command(step: Step, cfg: RunConfig, *, resume: bool = False, overwrite: bool = False) -> list[str]:
    """Exact argv for a step under ``cfg``.

    ``resume`` adds the script's own resume flag. ``overwrite`` adds the flags with which the script replaces the files
    of an earlier attempt; with ``resume`` it replaces only those that it does not keep.
    """
    if step.raw_command is not None:
        return list(step.raw_command)
    assert step.script is not None, step.id
    if step.required_seed_preset and cfg.seed_preset != step.required_seed_preset:
        raise ValueError(f"{step.id}: runs only under --seed-preset {step.required_seed_preset}, not "
                         f"{cfg.seed_preset!r}: {step.notes}")
    check_ten_seed(step, cfg)
    args = list(step.args)
    preset = cfg.seed_preset
    ten_suffix = p1_ten_seed_suffix(step, cfg)
    if ten_suffix is not None and step.args_10seed:
        replacement = list(_ten_seed_paths(step.args_10seed, ten_suffix))
        for flag in (a for a in replacement if a.startswith("--")):
            args = _drop_flag_with_values(args, flag)
        args += replacement
    if preset != "registered":
        if step.seed_mode == PRESET_TEN_SEED_ONLY:
            if ten_suffix is not None:
                args += ["--seed-preset", preset]
        elif step.seed_mode in PRESET_SEED_MODES:
            if step.seed_mode == "preset_replaces_seeds":
                args = _drop_flag_with_values(_drop_flag_with_values(args, "--seeds"), "--seed")
            args += ["--seed-preset", preset]
        elif step.seed_mode == "config10":
            if preset in TEN_SEED_PRESETS_FOR_LLM:
                if not step.config_10seed:
                    raise ValueError(f"{step.id}: no 10-seed config")
                args = _drop_flag_with_values(args, "--config") + ["--config", step.config_10seed]
            elif preset != "dev5":
                raise ValueError(
                    f"{step.id}: the LLM scripts have no {preset!r} configuration; their 10-seed YAMLs keep the "
                    f"five registered seeds and add five of their own, so only {TEN_SEED_PRESETS_FOR_LLM} maps onto them"
                )
    if cfg.threads is not None and step.thread_flag:
        args = _drop_flag_with_values(args, step.thread_flag) + [step.thread_flag, str(cfg.threads)]
    if cfg.with_controls and step.control_args:
        if "--regimes" in step.control_args:
            args = _drop_flag_with_values(args, "--regimes")
        args += list(step.control_args)
    extra = dict(cfg.extra_args).get(step.id)
    if extra:
        args += list(extra)
    if resume and step.resume_args:
        args += list(step.resume_args)
    if step.fresh_args and not resume:
        args += list(step.fresh_args)
    if overwrite:
        args += [a for a in step.overwrite_args if a not in args]
    dev = effective_device(step, cfg)
    if step.cuda_capable:
        args += ["--device", dev]
    head: list[str] = [cfg.python]
    if dev == "cuda":
        head += ["scripts/launch_deterministic.py"] + (["--warn-only"] if cfg.deterministic_warn_only else []) + ["--"]
    return head + [step.script] + args


def step_threads(step: Step, cfg: RunConfig) -> tuple[int, str]:
    """CPU threads a step uses, for the scheduler's budget, and where that number comes from.

    ``--threads`` when given and the step takes a thread flag; else the thread flag's value in the
    built command (manifest arguments or ``--extra-args``); else the script's known pin; else
    ``--threads`` (the orchestrator pins OMP/MKL to it in the child environment); else
    ``UNKNOWN_STEP_THREADS``.
    """
    if cfg.threads is not None and step.thread_flag:
        return int(cfg.threads), "--threads"
    if step.thread_flag and step.raw_command is None:
        cmd = build_command(step, cfg)
        idx = [i for i, a in enumerate(cmd) if a == step.thread_flag]
        if idx and idx[-1] + 1 < len(cmd):
            try:
                return int(cmd[idx[-1] + 1]), "command"
            except ValueError:
                pass
    if step.threads_pin is not None:
        return int(step.threads_pin), "script pin"
    if cfg.threads is not None:
        return int(cfg.threads), "--threads (environment)"
    return UNKNOWN_STEP_THREADS, "unknown"


def outputs_overlap(a: Iterable[str], b: Iterable[str]) -> list[tuple[str, str]]:
    """Pairs of declared output paths that are equal or nested one inside the other."""
    out: list[tuple[str, str]] = []
    for x in a:
        xs = x.rstrip("/")
        for y in b:
            ys = y.rstrip("/")
            if xs == ys or xs.startswith(ys + "/") or ys.startswith(xs + "/"):
                out.append((x, y))
    return out


def step_env(step: Step, cfg: RunConfig, *, online: bool, repo_root: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Child environment: offline Hub (unless the step needs the network), thread pins, CUDA determinism.

    ``PYTHONUTF8`` and ``PYTHONIOENCODING`` make the child's stdio UTF-8, so a script printing a
    non-ASCII character into its log does not die on a cp1252 console encoding (Windows).
    """
    env = dict(os.environ if base is None else base)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["USE_TF"] = "0"
    env["TRANSFORMERS_NO_TF"] = "1"
    paths = [str(repo_root / "src"), str(repo_root / "llm_efe_picbreeder" / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if not online and not step.needs_network:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    else:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("HF_DATASETS_OFFLINE", None)
    if cfg.threads is not None:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(cfg.threads)
    dev = effective_device(step, cfg)
    env["EFE_DEVICE"] = dev
    if dev == "cuda":
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return env


def format_plan(steps: Sequence[Step], cfg: RunConfig, state: Mapping[str, Any] | None = None) -> str:
    """Human-readable plan: order, estimates, dependencies, device and the exact command."""
    lines: list[str] = []
    total = 0.0
    total_upper = 0.0
    unknown: list[str] = []
    done = (state or {}).get("steps", {})
    lines.append(f"Plan: {len(steps)} steps, device={cfg.device}, threads={cfg.threads or 'script defaults'}, "
                 f"seed_preset={cfg.seed_preset}, with_controls={cfg.with_controls}")
    lines.append("Estimates are workstation hours from the manifest (CPU, 6 to 8 threads); other hardware differs.")
    lines.append("")
    for i, s in enumerate(steps, 1):
        est = s.estimate_h
        ten_seed = (p1_ten_seed_suffix(s, cfg) is not None
                    or (s.seed_mode == "config10" and cfg.seed_preset in TEN_SEED_PRESETS_FOR_LLM))
        use_ten = ten_seed and s.estimate_10seed_h is not None
        if use_ten:
            est = s.estimate_10seed_h
        if est is None:
            unknown.append(s.id)
            est_txt = "not measured"
        else:
            total += est
            total_upper += max(est, s.estimate_upper_h or est)
            est_txt = (f"{est:.2f} h" + (" (ten-seed)" if use_ten else "")
                       + (f" (upper {s.estimate_upper_h:.1f} h)" if s.estimate_upper_h else ""))
        status = done.get(s.id, {}).get("status", "pending")
        flags = []
        if not s.in_manifest:
            flags.append("not in manifest")
        if s.control_only:
            flags.append("stage 2 control")
        if s.needs_network:
            flags.append("needs network")
        lines.append(f"{i:>2}. {s.id} [{s.paper}] {s.title}")
        thr, thr_src = step_threads(s, cfg)
        lines.append(f"    estimate {est_txt} | device {effective_device(s, cfg)} | threads {thr} ({thr_src}) | status {status}"
                     + (f" | {', '.join(flags)}" if flags else ""))
        s_needs = step_needs(s, cfg)
        lines.append(f"    needs: {', '.join(s_needs) if s_needs else '-'}")
        lines.append(f"    outputs: {', '.join(step_outputs(s, cfg)) or '-'}")
        if s.notes:
            lines.append(f"    note: {s.notes}")
        lines.append("    $ " + shlex.join(build_command(s, cfg)))
    lines.append("")
    lines.append(f"Total estimate: {total:.1f} h (with Paper 3 upper bounds {total_upper:.1f} h)"
                 + (f"; not measured: {', '.join(unknown)}" if unknown else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Environment probes (injectable for tests)
# ---------------------------------------------------------------------------


@dataclass
class GitProbe:
    """Git queries used by the orchestrator."""

    repo_root: Path

    def _run(self, *args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=str(self.repo_root), capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    def commit(self) -> str:
        out = self._run("rev-parse", "HEAD")
        return out.strip() if out and out.strip() else "unknown"

    def dirty_code_paths(self) -> list[str]:
        """Tracked files that differ from HEAD, outside the output trees (the scripts rewrite those)."""
        out = self._run("status", "--porcelain", "--untracked-files=no")
        if out is None:
            return ["<git unavailable>"]
        paths = []
        for line in out.splitlines():
            p = line[3:].strip().strip('"')
            if " -> " in p:
                p = p.split(" -> ", 1)[1]
            if not any(p == t or p.startswith(t + "/") for t in OUTPUT_TREES):
                paths.append(p)
        return paths

    def tracked_files(self) -> set[str]:
        out = self._run("ls-files", "-z", *OUTPUT_TREES)
        return {p for p in (out or "").split("\0") if p}


def probe_runtime(device: str) -> dict[str, Any]:
    from efe_picbreeder.device import describe_runtime

    return describe_runtime(device)


def run_determinism_check(device: str, *, threads: int, passes: int, json_out: Path, python: str,
                          repo_root: Path, warn_only: bool) -> dict[str, Any]:
    """Run ``scripts/check_determinism.py`` in a child process and return its JSON record."""
    cmd = [python, "scripts/check_determinism.py", "--device", device, "--threads", str(threads),
           "--passes", str(passes), "--json-out", str(json_out)]
    if warn_only:
        cmd.append("--warn-only")
    env = dict(os.environ)
    if device == "cuda":
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    print(f"[determinism] {shlex.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    try:
        rec = json.loads(json_out.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        rec = {"passed": False, "error": f"exit {r.returncode}", "stderr_tail": r.stderr[-2000:], "device": device}
    rec["exit_code"] = r.returncode
    return rec


# ---------------------------------------------------------------------------
# State file
# ---------------------------------------------------------------------------


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(s: str | None) -> float | None:
    if not s:
        return None
    return _dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp()


def load_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def record_override(state: dict[str, Any], flag: str, detail: Any) -> None:
    state.setdefault("overrides", []).append({"flag": flag, "at": _now(), "detail": detail})


# ---------------------------------------------------------------------------
# Output persistence (Drive) and freshness
# ---------------------------------------------------------------------------


def _iter_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            p = Path(dirpath) / fn
            if not p.is_symlink():
                yield p


def sync_tree(src: Path, dst: Path, *, delete_extraneous: bool, settle_s: float = 0.0) -> dict[str, int]:
    """Make ``dst`` match ``src`` file by file (``src`` wins whenever size or mtime differ).

    Copies go through a temporary name and keep the source mtime, so equal files are skipped next
    time. ``settle_s`` skips source files modified within the last ``settle_s`` seconds (files a
    running step may still be writing). With ``delete_extraneous`` files present only in ``dst`` are
    removed.
    """
    copied = skipped = deleted = 0
    now = time.time()
    seen: set[Path] = set()
    for f in _iter_files(src):
        rel = f.relative_to(src)
        seen.add(rel)
        st = f.stat()
        if settle_s and now - st.st_mtime < settle_s:
            skipped += 1
            continue
        t = dst / rel
        if t.exists():
            ts = t.stat()
            if ts.st_size == st.st_size and abs(ts.st_mtime - st.st_mtime) < 2.0:
                continue
        t.parent.mkdir(parents=True, exist_ok=True)
        tmp = t.with_name(t.name + ".synctmp")
        shutil.copy2(f, tmp)
        os.replace(tmp, t)
        copied += 1
    if delete_extraneous and dst.exists():
        for f in list(_iter_files(dst)):
            if f.relative_to(dst) not in seen:
                f.unlink()
                deleted += 1
    return {"copied": copied, "deleted": deleted, "skipped_unsettled": skipped}


class OutputMirror:
    """Restore the output trees from ``root`` at start and mirror them back afterwards."""

    def __init__(self, repo_root: Path, root: Path | None) -> None:
        self.repo_root = repo_root
        self.root = root
        self.restored = False

    def restore(self) -> dict[str, Any]:
        if self.root is None:
            return {}
        out = {}
        for t in OUTPUT_TREES:
            out[t] = sync_tree(self.root / t, self.repo_root / t, delete_extraneous=False)
        self.restored = True
        return out

    def mirror(self, *, settle_s: float = 0.0) -> dict[str, Any]:
        if self.root is None or not self.restored:
            return {}
        out = {}
        for t in OUTPUT_TREES:
            out[t] = sync_tree(self.repo_root / t, self.root / t, delete_extraneous=settle_s == 0.0, settle_s=settle_s)
        return out

    def mirror_paths(self, rel_paths: Iterable[str]) -> dict[str, Any]:
        """Mirror only these repo-relative output paths (a finished step's folders while others still run)."""
        if self.root is None or not self.restored:
            return {}
        return {p: sync_tree(self.repo_root / p, self.root / p, delete_extraneous=True) for p in rel_paths}


def stale_files(repo_root: Path, rel_dirs: Iterable[str], before_ts: float, tracked: set[str],
                exclude: Iterable[str] = ()) -> list[str]:
    """Untracked files under ``rel_dirs`` last modified before ``before_ts`` (repo-relative POSIX)."""
    excl = tuple(e.rstrip("/") + "/" for e in exclude)
    out: list[str] = []
    for rd in rel_dirs:
        for f in _iter_files(repo_root / rd):
            rel = f.relative_to(repo_root).as_posix()
            if rel in tracked or rel.startswith(excl):
                continue
            if f.stat().st_mtime < before_ts:
                out.append(rel)
    return out


# ---------------------------------------------------------------------------
# Provenance check
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _embedded_commits(obj: Any) -> list[str]:
    """Git commits recorded at the top level of a result JSON (provenance, git, fingerprint records)."""
    found: list[str] = []
    if not isinstance(obj, dict):
        return found
    for key in ("provenance", "git", "fingerprint", "run_fingerprint"):
        v = obj.get(key)
        if isinstance(v, dict):
            for ck in ("git_commit", "commit"):
                c = v.get(ck)
                if isinstance(c, str) and len(c) >= 7:
                    found.append(c)
    c = obj.get("git_commit")
    if isinstance(c, str) and len(c) >= 7:
        found.append(c)
    return found


def _commit_matches(recorded: str, commit: str) -> bool:
    return commit.startswith(recorded) or recorded.startswith(commit)


def owned_exclusions(step_id: str, steps: Sequence[Step], cfg: RunConfig) -> list[str]:
    """Output paths of other steps nested inside this step's outputs."""
    mine = step_outputs(next(s for s in steps if s.id == step_id), cfg)
    out = []
    for s in steps:
        if s.id == step_id:
            continue
        for o in step_outputs(s, cfg):
            if any(o != m and o.startswith(m.rstrip("/") + "/") for m in mine):
                out.append(o)
    return out


def holds_only_own_files(step: Step, steps: Sequence[Step], cfg: RunConfig, rec: Mapping[str, Any], repo_root: Path) -> bool:
    """Whether ``step`` ran before in this campaign and no file in its output folders is older than its first attempt.

    ``rec`` is the step's record in the state file, empty for a step that never ran.
    """
    attempts = [*(rec.get("previous_attempts") or ()), rec]
    first = _parse_time(attempts[0].get("started_at"))
    return first is not None and not stale_files(repo_root, step_outputs(step, cfg), first, set(),
                                                 exclude=owned_exclusions(step.id, steps, cfg))


def write_step_manifest(step: Step, steps: Sequence[Step], cfg: RunConfig, rec: Mapping[str, Any],
                        repo_root: Path, manifest_dir: Path) -> dict[str, Any]:
    """Hash every file a completed step left in its outputs; flag files older than the step's start."""
    start = _parse_time(rec.get("started_at")) or 0.0
    excl = tuple(e.rstrip("/") + "/" for e in owned_exclusions(step.id, steps, cfg))
    files: dict[str, Any] = {}
    for rd in step_outputs(step, cfg):
        for f in _iter_files(repo_root / rd):
            rel = f.relative_to(repo_root).as_posix()
            if rel.startswith(excl):
                continue
            st = f.stat()
            files[rel] = {"sha256": _sha256(f), "size": st.st_size, "mtime": st.st_mtime,
                          "written_by_step": st.st_mtime >= start - 2.0}
            if not files[rel]["written_by_step"]:
                # A file kept from an earlier attempt of this step (a script-level resume): name that attempt.
                for att in rec.get("previous_attempts") or ():
                    a0, a1 = _parse_time(att.get("started_at")), _parse_time(att.get("ended_at"))
                    if a0 is not None and st.st_mtime >= a0 - 2.0 and (a1 is None or st.st_mtime <= a1 + 2.0):
                        files[rel]["written_by_attempt"] = {k: att.get(k) for k in ("started_at", "git_commit", "uncommitted_code")}
                        break
    man = {"step": step.id, "git_commit": rec.get("git_commit"), "device": rec.get("device"),
           "started_at": rec.get("started_at"), "ended_at": rec.get("ended_at"), "command": rec.get("command"),
           "files": files}
    manifest_dir.mkdir(parents=True, exist_ok=True)
    save_state(manifest_dir / f"{step.id}.json", man)
    return man


def dependency_issues(state: Mapping[str, Any], step: Step, cfg: RunConfig, repo_root: Path) -> list[str]:
    """Dependencies of a completed step that ran again after the step had started, so that it read earlier files.

    A dependency taken from another campaign is looked up in that campaign's state file, if the file still exists, and
    is also reported when it is no longer completed there.
    """
    started = _parse_time(state["steps"][step.id].get("started_at"))
    if started is None:
        return []
    issues: list[str] = []
    for d in step_needs(step, cfg):
        dep, where = state["steps"].get(d) or {}, ""
        if dep.get("status") != "completed":
            taken = [e["state_file"] for e in state.get("external_dependencies") or ()
                     if d in e["steps"] and (_parse_time(e["at"]) or 0.0) <= started]
            other = load_state(repo_root / taken[-1]) if taken else None
            if other is None:
                continue
            dep, where = (other.get("steps") or {}).get(d) or {}, f" in {taken[-1]}"
            if dep.get("status") != "completed":
                issues.append(f"{d}, which it depends on, is no longer completed{where}")
                continue
        ended = _parse_time(dep.get("ended_at"))
        if ended is not None and started < ended:
            issues.append(f"started before the present run of {d}{where}, which it depends on, had ended")
    return issues


def provenance_check(state: Mapping[str, Any], steps: Sequence[Step], cfg: RunConfig, repo_root: Path,
                     manifest_dir: Path) -> dict[str, Any]:
    """Check every completed step's outputs against its manifest and the campaign commit."""
    commit = str(state.get("git_commit"))
    by_id = {s.id: s for s in steps}
    report: dict[str, Any] = {"git_commit": commit, "steps": {}, "passed": True}
    for sid, rec in state.get("steps", {}).items():
        if rec.get("status") != "completed" or sid not in by_id:
            continue
        step = by_id[sid]
        issues: list[str] = []
        if not _commit_matches(str(rec.get("git_commit")), commit):
            issues.append(f"step ran at {rec.get('git_commit')}")
        if rec.get("uncommitted_code"):
            issues.append(f"started with uncommitted changes in {', '.join(rec['uncommitted_code'][:5])}"
                          + (" ..." if len(rec["uncommitted_code"]) > 5 else ""))
        issues += dependency_issues(state, step, cfg, repo_root)
        mpath = manifest_dir / f"{sid}.json"
        man = load_state(mpath)
        if man is None:
            issues.append("no step manifest")
            report["steps"][sid] = {"issues": issues}
            report["passed"] = False
            continue
        excl = tuple(e.rstrip("/") + "/" for e in owned_exclusions(sid, steps, cfg))
        current = {f.relative_to(repo_root).as_posix(): f for rd in step_outputs(step, cfg)
                   for f in _iter_files(repo_root / rd)}
        current = {k: v for k, v in current.items() if not k.startswith(excl)}
        # A file kept from an earlier attempt is fine when that attempt ran at the campaign commit (a
        # resume the script verified); otherwise, or when no attempt can be named, it is reported.
        stale = [k for k, v in man["files"].items() if not v.get("written_by_step")
                 and not _commit_matches(str((v.get("written_by_attempt") or {}).get("git_commit")), commit)]
        uncommitted = [k for k, v in man["files"].items() if (v.get("written_by_attempt") or {}).get("uncommitted_code")]
        missing = [k for k in man["files"] if k not in current]
        unrecorded = [k for k in current if k not in man["files"]]
        changed = [k for k, v in man["files"].items() if k in current and current[k].stat().st_size != v["size"]]
        changed += [k for k, v in man["files"].items() if k in current and k not in changed
                    and abs(current[k].stat().st_mtime - v["mtime"]) >= 2.0 and _sha256(current[k]) != v["sha256"]]
        foreign: list[str] = []
        for k, f in current.items():
            if f.name.endswith("provenance.json") or (f.suffix == ".json" and f.stat().st_size < 20_000_000):
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                    continue
                commits = _embedded_commits(obj)
                if any(not _commit_matches(c, commit) for c in commits):
                    foreign.append(k)
        for name, lst in (("files older than the step (not written by it)", stale),
                          ("files kept from an attempt that started with uncommitted changes", uncommitted),
                          ("files missing since the step", missing),
                          ("files added after the step", unrecorded), ("files changed after the step", changed),
                          ("provenance records at another commit", foreign)):
            if lst:
                issues.append(f"{len(lst)} {name}: {', '.join(sorted(lst)[:5])}" + (" ..." if len(lst) > 5 else ""))
        report["steps"][sid] = {"files": len(man["files"]), "issues": issues}
        if issues:
            report["passed"] = False
    return report


def write_summary(state: Mapping[str, Any], prov: Mapping[str, Any], steps: Sequence[Step], path_md: Path) -> None:
    lines = ["# Stage 3 re-run summary", "",
             f"Commit `{state.get('git_commit')}`, device `{state.get('settings', {}).get('device')}` "
             f"({state.get('accelerator')}), campaign started {state.get('campaign_started_at')}, written {_now()}.", ""]
    lines += ["| Step | Paper | Status | Device | Hours | Exit | Provenance |", "|---|---|---|---|---|---|---|"]
    by_id = {s.id: s for s in steps}
    for sid, rec in state.get("steps", {}).items():
        a, b = _parse_time(rec.get("started_at")), _parse_time(rec.get("ended_at"))
        hours = f"{(b - a) / 3600:.2f}" if a and b else ""
        p = prov.get("steps", {}).get(sid)
        ptxt = "" if p is None else ("ok" if not p.get("issues") else "; ".join(p["issues"]))
        lines.append(f"| {sid} | {by_id[sid].paper if sid in by_id else ''} | {rec.get('status')} | {rec.get('device')} | "
                     f"{hours} | {rec.get('exit_code', '')} | {ptxt} |")
    lines += ["", f"Provenance check passed: {prov.get('passed')}.", ""]
    if state.get("overrides"):
        lines += ["Overrides in force:", ""] + [f"- `{o['flag']}` at {o['at']}: {o['detail']}" for o in state["overrides"]] + [""]
    dets = state.get("determinism_checks", [])
    if dets:
        lines += ["Determinism checks:", ""] + [
            f"- {d.get('at')} {d.get('device')}: passed={d.get('passed')}, differing passes {d.get('differing_passes')} "
            f"of {d.get('repeat_passes')}" for d in dets] + [""]
    path_md.parent.mkdir(parents=True, exist_ok=True)
    path_md.write_text("\n".join(lines), encoding="utf-8")
    save_state(path_md.with_suffix(".json"), {"state_steps": state.get("steps", {}), "provenance": prov,
                                               "overrides": state.get("overrides", [])})


# ---------------------------------------------------------------------------
# Lock (one orchestrator per state file)
# ---------------------------------------------------------------------------


class StateLock:
    """Lock file beside the state file with a heartbeat; a heartbeat older than ``stale_s`` is broken."""

    def __init__(self, state_path: Path, stale_s: float = 900.0) -> None:
        self.path = state_path.with_name(state_path.name + ".lock")
        self.stale_s = stale_s

    def acquire(self, force: bool = False) -> None:
        if self.path.exists() and not force:
            try:
                info = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                info = {}
            age = time.time() - float(info.get("heartbeat", 0))
            if age < self.stale_s:
                raise RuntimeError(f"state file is locked by {info.get('host')} pid {info.get('pid')} "
                                   f"(heartbeat {age:.0f} s ago); pass --break-lock if that process is gone")
        self.beat()

    def beat(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "heartbeat": time.time()}),
                             encoding="utf-8")

    def release(self) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None, help="Default: $EFE_DEVICE, else cpu.")
    ap.add_argument("--threads", type=int, default=None, help="Override thread counts (default: each script's own pin).")
    ap.add_argument("--papers", nargs="+", choices=PAPERS, default=None)
    ap.add_argument("--only", nargs="+", default=None, metavar="STEP")
    ap.add_argument("--skip", nargs="+", default=None, metavar="STEP")
    ap.add_argument("--seed-preset", choices=SEED_PRESET_CHOICES, default="registered",
                    help="registered: each script's registered seeds (the five dev5 seeds; three for Kumar and UFR forgetting).")
    ap.add_argument("--with-controls", action="store_true", help="Turn on the stage 2 controls (manifest, last section).")
    ap.add_argument("--extra-args", action="append", default=[], metavar="STEP=ARGS",
                    help="Extra arguments for one step, e.g. p1_cascading='--heldout-critic-model openai/clip-vit-base-patch16'.")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan and commands; run nothing.")
    ap.add_argument("--status", action="store_true", help="Print progress from the state file; run nothing.")
    ap.add_argument("--check-only", action="store_true", help="Run only the provenance check and write the summary.")
    ap.add_argument("--state-file", type=Path, default=None)
    ap.add_argument("--deps-from-state", type=Path, default=None, metavar="STATE",
                    help="Count a dependency as met when it is not selected here and is completed in this other "
                         "campaign's state file (for example the main campaign's hero run); recorded in the state file.")
    ap.add_argument("--output-root", type=Path, default=None, help="Persistent mirror of the output trees (Drive).")
    ap.add_argument("--sync-every-min", type=float, default=60.0)
    ap.add_argument("--online", action="store_true", help="Do not set HF_HUB_OFFLINE for the steps.")
    ap.add_argument("--resume-interrupted", action="store_true",
                    help="On retry, pass the script's own --resume, which keeps runs whose fingerprint matches (Paper 1 phase 5, "
                         "selector control and factorial, Paper 2 phases 2, 3 and 5b, Papers 3 and 4) and computes the others "
                         "again, except the selector control, which stops at a stored run that does not match. The "
                         "fingerprints of Papers 2 and 4 do not include the commit.")
    ap.add_argument("--rerun", nargs="+", default=None, metavar="STEP",
                    help="Mark these steps, and the completed steps of this campaign that depend on them, pending again. "
                         "p1c_selector_ablated_ufr then keeps its stored runs that match; move its output folder away to "
                         "compute them again.")
    ap.add_argument("--determinism-passes", type=int, default=120)
    ap.add_argument("--determinism-threads", type=int, default=None)
    ap.add_argument("--deterministic-warn-only", action="store_true",
                    help="CUDA: warn instead of raising on ops without a deterministic kernel (recorded).")
    ap.add_argument("--keep-going", action="store_true", help="After a failed step, continue with steps that do not depend on it.")
    ap.add_argument("--jobs", type=int, default=1,
                    help="Run up to N steps at once, each after all its dependencies completed (default 1: one at a time). "
                         "Scheduling only: not a locked setting.")
    ap.add_argument("--thread-budget", type=int, default=16,
                    help="With --jobs > 1, never start a step that would push the running steps' summed CPU threads "
                         "above this (default 16).")
    for flag, helptext in (
        ("--allow-commit-mismatch", "continue a state file written at another commit"),
        ("--allow-dirty", "run steps although tracked files differ from HEAD"),
        ("--allow-device-change", "continue a state file on another device or processor"),
        ("--allow-external-mismatch", "accept dependencies of --deps-from-state that ran at another commit, device or processor"),
        ("--allow-settings-change", "continue with other seed preset, controls, threads or extra args"),
        ("--allow-nondeterminism", "run although the determinism check found differing passes"),
        ("--allow-stale-outputs", "run although output folders hold files from before the campaign"),
        ("--allow-fp16-autocast", "run Paper 1 on a GPU without native BF16 (its autocast uses FP16 or emulated BF16)"),
        ("--break-lock", "ignore another orchestrator's lock on the state file"),
    ):
        ap.add_argument(flag, action="store_true", help=helptext + " (recorded in the state file)")
    return ap.parse_args(argv)


def _parse_extra(items: Sequence[str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    out: dict[str, tuple[str, ...]] = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"--extra-args expects STEP=ARGS, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = tuple(shlex.split(v))
    return tuple(sorted(out.items()))


def print_status(state: Mapping[str, Any] | None, steps: Sequence[Step]) -> None:
    if state is None:
        print("No state file yet.")
        return
    print(f"commit {state.get('git_commit')} | device {state.get('settings', {}).get('device')} | {state.get('accelerator')}")
    recs = state.get("steps", {})
    done_h = left_h = 0.0
    for s in steps:
        rec = recs.get(s.id)
        st = rec.get("status") if rec else "pending"
        a, b = (_parse_time(rec.get("started_at")), _parse_time(rec.get("ended_at"))) if rec else (None, None)
        took = f"{(b - a) / 3600:.2f} h" if a and b else ("running since " + rec["started_at"] if st == "running" else "")
        if st == "completed":
            done_h += s.estimate_h or 0.0
        elif rec is not None or not s.control_only:
            left_h += s.estimate_h or 0.0
        print(f"  {st:<11} {s.id:<30} {took}")
    print(f"Estimated workstation hours: {done_h:.1f} done, {left_h:.1f} left.")


def run(
    argv: Sequence[str] | None = None,
    *,
    steps: Sequence[Step] | None = None,
    repo_root: Path = REPO_ROOT,
    git: GitProbe | None = None,
    runtime_probe: Callable[[str], dict[str, Any]] = probe_runtime,
    determinism_runner: Callable[..., dict[str, Any]] = run_determinism_check,
) -> int:
    """Entry point; the keyword arguments exist so tests can inject a fake step list and probes."""
    args = parse_args(argv)
    from efe_picbreeder.device import accelerator_name, resolve_device_choice

    all_steps = list(steps) if steps is not None else default_steps()
    validate_dag(all_steps)
    git = git or GitProbe(repo_root)
    read_only = bool(args.dry_run or args.status or args.check_only)
    if read_only and args.device in ("cpu", "cuda"):
        device = args.device  # show the plan for a device this machine may not have
    else:
        device = resolve_device_choice(args.device)
    cfg = RunConfig(device=device, threads=args.threads, seed_preset=args.seed_preset, with_controls=args.with_controls,
                    extra_args=_parse_extra(args.extra_args), deterministic_warn_only=args.deterministic_warn_only)
    try:
        selected = select_steps(all_steps, papers=args.papers, only=args.only, skip=args.skip,
                                with_controls=args.with_controls, seed_preset=args.seed_preset)
        for s in selected:
            build_command(s, cfg)  # raises early on impossible seed-preset combinations
        rerun = steps_to_rerun(args.rerun or (), all_steps, cfg)
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    if not (args.only or args.status or args.check_only):
        for s in all_steps:
            why = left_out_reason(s, cfg.seed_preset)
            if why and s.paper in (args.papers or PAPERS) and s.id not in (args.skip or ()):
                print(f"[left out] {s.id}: {why}", flush=True)

    state_path: Path = args.state_file or ((args.output_root / "rerun_campaign" / "state.json") if args.output_root
                                           else repo_root / "outputs" / "rerun_campaign" / "state.json")
    state_dir = state_path.parent
    state = load_state(state_path)

    if args.jobs < 1 or args.thread_budget < 1:
        print("REFUSED: --jobs and --thread-budget must be positive", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    if args.dry_run:
        print(format_plan(selected, cfg, state))
        print(f"\nScheduling: --jobs {args.jobs}"
              + (f", thread budget {args.thread_budget}, overlapping outputs never co-scheduled" if args.jobs > 1 else " (one step at a time)"))
        print(f"State file: {state_path}" + (" (exists)" if state else " (new)"))
        return 0
    if args.status:
        print_status(state, all_steps)
        return 0

    commit = git.commit()
    if args.check_only:
        if state is None:
            print("No state file.", file=sys.stderr)
            return EXIT_REFUSED
        cfg_locked = cfg_from_state(state, cfg)
        prov = provenance_check(state, all_steps, cfg_locked, repo_root, state_dir / "provenance")
        write_summary(state, prov, all_steps, state_dir / "rerun_summary.md")
        print(json.dumps({"provenance_passed": prov["passed"], "summary": str(state_dir / "rerun_summary.md")}))
        return 0 if prov["passed"] else EXIT_PROVENANCE

    def refuse(msg: str) -> int:
        print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
        return EXIT_REFUSED

    runtime = runtime_probe(device)
    accel = accelerator_name(runtime)
    processors = runtime_lock(runtime)
    if device == "cuda" and not runtime.get("cuda_bf16_supported", False):
        if not args.allow_fp16_autocast:
            return refuse(f"{accel} has no native BF16; Paper 1's CUDA autocast would use FP16 or emulated BF16. "
                          "Use a BF16 GPU (L4, A100) or pass --allow-fp16-autocast.")
        fp16_override = True
    else:
        fp16_override = False

    old_steps = (state or {}).get("steps") or {}
    to_run = [s.id for s in selected if old_steps.get(s.id, {}).get("status") != "completed" or s.id in rerun]
    dirty = git.dirty_code_paths() if to_run else []
    if dirty and not args.allow_dirty:
        return refuse(f"tracked files differ from HEAD {commit[:10]}: {dirty[:8]}. Commit first or pass --allow-dirty.")
    if state is None or not old_steps:  # no step has started yet: nothing binds the campaign to an earlier session
        earlier = state or {}
        state = {
            "schema": STATE_SCHEMA, "created_at": _now(), "campaign_started_at": _now(), "git_commit": commit,
            "settings": cfg.locked_settings(), "accelerator": accel, "processors": processors,
            "runtime_at_start": runtime, "overrides": [], "determinism_checks": list(earlier.get("determinism_checks") or ()),
            "sessions": list(earlier.get("sessions") or ()), "steps": {},
        }
    else:
        if state.get("schema") != STATE_SCHEMA:
            return refuse(f"state schema {state.get('schema')} != {STATE_SCHEMA}")
        if state.get("git_commit") != commit:
            if not args.allow_commit_mismatch:
                return refuse(f"state file was written at commit {state.get('git_commit')}, checkout is at {commit}. "
                              "All results must come from one commit; check out that commit or pass --allow-commit-mismatch.")
            record_override(state, "--allow-commit-mismatch", {"state": state.get("git_commit"), "checkout": commit})
        locked = state.get("settings", {})
        if locked.get("device") != cfg.device or state.get("processors") != processors:
            if not args.allow_device_change:
                return refuse(f"state file is for device {locked.get('device')} with {state.get('processors')}, "
                              f"this session is {cfg.device} with {processors}. Results from different processors or "
                              "PyTorch builds must not be mixed; pass --allow-device-change to do it anyway.")
            record_override(state, "--allow-device-change", {"state": [locked.get("device"), state.get("processors")],
                                                              "session": [cfg.device, processors]})
        mine = cfg.locked_settings()
        diff = {k: (locked.get(k), mine[k]) for k in mine if k != "device" and locked.get(k) != mine[k]}
        if diff:
            if not args.allow_settings_change:
                return refuse(f"settings differ from the state file: {diff}. Pass --allow-settings-change to continue.")
            record_override(state, "--allow-settings-change", diff)

    if dirty:
        record_override(state, "--allow-dirty", {"dirty_paths": dirty})
    if fp16_override:
        record_override(state, "--allow-fp16-autocast", {"gpu": accel})
    lock = StateLock(state_path)
    try:
        lock.acquire(force=args.break_lock)
    except RuntimeError as exc:
        return refuse(str(exc))
    if args.break_lock:
        record_override(state, "--break-lock", {})

    mirror = OutputMirror(repo_root, args.output_root)
    # Nothing is written to state.json until every pre-flight refusal has passed; only the determinism check
    # comes later, and its result is kept. The output trees are mirrored back only once a step has started or
    # nothing was left to run.
    session_committed = mirror_at_end = False
    try:
        if args.output_root is not None:
            print(f"[sync] restoring output trees from {args.output_root}", flush=True)
            print(f"[sync] {mirror.restore()}", flush=True)
        state["sessions"].append({"started_at": _now(), "host": socket.gethostname(), "argv": list(argv or sys.argv[1:]),
                                  "python": platform.python_version(), "jobs": args.jobs,
                                  "thread_budget": args.thread_budget if args.jobs > 1 else None})
        recs: dict[str, Any] = state["steps"]
        for sid, rec in recs.items():
            if rec.get("status") == "running":
                rec["status"] = "interrupted"
                rec["note"] = "session ended while the step ran"
        for sid in rerun:
            if sid in recs:
                recs[sid]["status"] = "pending"
                recs[sid]["note"] = "marked for rerun" if sid in args.rerun else "marked for rerun with a step it depends on"
                print(f"[rerun] {sid}: {recs[sid]['note']}" + ("" if sid in {s.id for s in selected} else " (not selected in this session)"),
                      flush=True)

        pending = [s for s in selected if recs.get(s.id, {}).get("status") != "completed"]
        completed = {sid for sid, r in recs.items() if r.get("status") == "completed"}
        selected_ids = {s.id for s in selected}
        needs_of = {s.id: step_needs(s, cfg) for s in selected}
        if args.deps_from_state is not None:
            ext_state = load_state(args.deps_from_state)
            if ext_state is None:
                return refuse(f"--deps-from-state {args.deps_from_state} does not exist")
            ext_done = {sid for sid, r in (ext_state.get("steps") or {}).items() if r.get("status") == "completed"}
            # Precedence: completed in this campaign's state, then selected here (run in this campaign even
            # when the other state lists it as failed), then completed in the other state.
            used = sorted({d for s in pending for d in needs_of[s.id]
                           if d not in completed and d not in selected_ids and d in ext_done})
            mismatch = external_mismatch(ext_state, used, commit=commit, device=cfg.device, processors=processors)
            if mismatch:
                print(f"WARNING: {args.deps_from_state} holds dependencies from other conditions than this session: "
                      f"{'; '.join(mismatch)}", file=sys.stderr, flush=True)
                if not args.allow_external_mismatch:
                    return refuse("results of different commits, devices or processors must not be mixed; "
                                  "pass --allow-external-mismatch to do it anyway.")
                record_override(state, "--allow-external-mismatch", {"state_file": str(args.deps_from_state), "differences": mismatch})
            completed |= set(used)
            state.setdefault("external_dependencies", []).append({
                "at": _now(), "state_file": str(args.deps_from_state.absolute()), "git_commit": ext_state.get("git_commit"),
                "settings": ext_state.get("settings"), "steps": used})
        missing_deps = sorted({f"{s.id} needs {d}" for s in pending for d in needs_of[s.id]
                               if d not in completed and d not in selected_ids})
        if missing_deps:
            return refuse("dependencies neither selected nor completed in this campaign: " + "; ".join(missing_deps))
        step_thr = {s.id: step_threads(s, cfg) for s in pending}
        if args.jobs > 1:
            over = {sid: t for sid, (t, _) in step_thr.items() if t > args.thread_budget}
            if over:
                return refuse(f"steps use more threads than --thread-budget {args.thread_budget}: {over}. "
                              "Raise the budget, lower --threads, or run them with --jobs 1.")
        if not pending:
            session_committed = mirror_at_end = True
            print("Nothing to run: every selected step is completed.", flush=True)
        else:
            campaign_ts = _parse_time(state["campaign_started_at"]) or 0.0
            tracked = git.tracked_files()
            stale: dict[str, list[str]] = {}
            for s in pending:
                lst = stale_files(repo_root, step_outputs(s, cfg), campaign_ts, tracked,
                                  exclude=owned_exclusions(s.id, all_steps, cfg))
                if lst:
                    stale[s.id] = lst
            if stale:
                summary = {k: f"{len(v)} files, e.g. {v[0]}" for k, v in stale.items()}
                if not args.allow_stale_outputs:
                    return refuse("output folders hold untracked files from before this campaign, which several scripts "
                                  f"reuse as caches: {summary}. Move them out of the checkout or pass --allow-stale-outputs.")
                record_override(state, "--allow-stale-outputs", summary)

            session_committed = True
            save_state(state_path, state)
            devices = sorted({effective_device(s, cfg) for s in pending})
            det_threads = args.determinism_threads or args.threads or min(8, os.cpu_count() or 1)
            det_by_device: dict[str, dict[str, Any]] = {}
            for dev in devices:
                out_json = state_dir / f"determinism_{_now().replace(':', '')}_{dev}.json"
                rec = determinism_runner(dev, threads=det_threads, passes=args.determinism_passes, json_out=out_json,
                                         python=cfg.python, repo_root=repo_root, warn_only=cfg.deterministic_warn_only)
                summary_rec = {"at": _now(), "device": dev, "threads": det_threads, "passed": bool(rec.get("passed")),
                               "differing_passes": rec.get("differing_passes"), "repeat_passes": rec.get("repeat_passes"),
                               "json": str(out_json)}
                state["determinism_checks"].append(summary_rec)
                det_by_device[dev] = summary_rec
                save_state(state_path, state)
                print(f"[determinism] {dev}: {summary_rec}", flush=True)
                if not summary_rec["passed"]:
                    if not args.allow_nondeterminism:
                        return refuse(f"determinism check on {dev} found differing or no repeat passes: {summary_rec}")
                    record_override(state, "--allow-nondeterminism", summary_rec)

            failed: set[str] = set()
            log_dir = state_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            outs = {s.id: step_outputs(s, cfg) for s in pending}
            budget = args.thread_budget if args.jobs > 1 else None
            # step id -> {"step", "proc", "fh", "rec", "threads", "log_path"}; one thread polls every handle.
            running: dict[str, dict[str, Any]] = {}
            queue = list(pending)  # manifest order, so dependencies precede their dependents
            stop_starting = False
            last_sync = last_beat = time.time()

            def used_threads() -> int:
                return sum(int(r["threads"]) for r in running.values())

            def running_txt() -> str:
                body = ", ".join(f"{sid}:{r['threads']}" for sid, r in running.items()) or "-"
                return f"running [{body}] {used_threads()}" + (f"/{budget}" if budget is not None else "") + " threads"

            def start(s: Step) -> None:
                nonlocal mirror_at_end
                mirror_at_end = True
                prev = recs.get(s.id, {})
                # A failed step also resumes: its scripts reuse only per-run checkpoints whose config fingerprint matches.
                retry_resume = bool(args.resume_interrupted and (s.resume_args or s.fresh_args)
                                    and prev.get("status") in ("interrupted", "failed"))
                cmd = build_command(s, cfg, resume=retry_resume, overwrite=holds_only_own_files(s, all_steps, cfg, prev, repo_root))
                dev = effective_device(s, cfg)
                thr, thr_src = step_thr[s.id]
                log_path = log_dir / f"{s.id}.attempt{int(prev.get('attempts', 0)) + 1}.log"
                # The checkout can move during a long campaign; record the commit each step actually ran.
                step_commit = git.commit()
                uncommitted = [p for p in git.dirty_code_paths() if not p.endswith(".md")]
                rec = {
                    "status": "running", "attempts": int(prev.get("attempts", 0)) + 1, "started_at": _now(), "ended_at": None,
                    "exit_code": None, "log_path": str(log_path), "git_commit": step_commit,
                    "uncommitted_code": uncommitted, "device": dev,
                    "accelerator": accel if dev == cfg.device else probe_cpu_name(runtime),
                    "torch_version": runtime.get("torch"), "determinism_check": det_by_device.get(dev),
                    "command": cmd, "script_resume_used": retry_resume, "host": socket.gethostname(),
                    "threads": thr, "threads_source": thr_src,
                    "previous_attempts": prev.get("previous_attempts", []) + ([{k: prev.get(k) for k in
                                                                                ("status", "started_at", "ended_at", "exit_code", "log_path", "git_commit",
                                                                                 "uncommitted_code")}]
                                                                              if prev else []),
                }
                recs[s.id] = rec
                save_state(state_path, state)
                env = step_env(s, cfg, online=args.online, repo_root=repo_root)
                fh = log_path.open("w", encoding="utf-8")
                try:
                    fh.write(f"# {s.id} attempt {rec['attempts']} at {rec['started_at']} commit {step_commit} device {dev}\n"
                             f"# $ {shlex.join(cmd)}\n")
                    fh.flush()
                    proc = subprocess.Popen(cmd, cwd=str(repo_root), env=env, stdout=fh, stderr=subprocess.STDOUT)
                except BaseException:
                    fh.close()
                    raise
                running[s.id] = {"step": s, "proc": proc, "fh": fh, "rec": rec, "threads": thr, "log_path": log_path}
                print(f"[start] {s.id} ({dev}, {thr} threads) -> {log_path} | {running_txt()}\n      $ {shlex.join(cmd)}",
                      flush=True)

            def finish(sid: str, code: int) -> None:
                r = running.pop(sid)
                r["fh"].close()
                s, rec = r["step"], r["rec"]
                rec["ended_at"] = _now()
                rec["exit_code"] = code
                rec["status"] = "completed" if code == 0 else "failed"
                if code == 0:
                    completed.add(sid)
                    man = write_step_manifest(s, all_steps, cfg, rec, repo_root, state_dir / "provenance")
                    rec["output_files"] = len(man["files"])
                    rec["output_files_not_written_by_step"] = sum(1 for v in man["files"].values() if not v["written_by_step"])
                else:
                    failed.add(sid)
                save_state(state_path, state)
                if args.output_root is not None:
                    if running:  # other steps still write their trees: mirror only this step's folders
                        print(f"[sync] {sid} outputs: {mirror.mirror_paths(outs[sid])}", flush=True)
                    else:
                        print(f"[sync] {mirror.mirror()}", flush=True)
                print(f"[done] {sid}: {rec['status']} (exit {code}) | {running_txt()}", flush=True)
                if code != 0 and not args.keep_going:
                    print(f"Stopping after the failed step {sid}; see {r['log_path']}."
                          + (f" Waiting for the running steps {sorted(running)}." if running else ""),
                          file=sys.stderr, flush=True)

            try:
                while queue or running:
                    started = finished = False
                    for s in list(queue):
                        blocked = [d for d in needs_of[s.id] if d in failed or (d not in completed and d not in selected_ids)]
                        if blocked:
                            print(f"[skip] {s.id}: dependency failed {blocked}", flush=True)
                            failed.add(s.id)
                            queue.remove(s)
                            continue
                        if stop_starting or len(running) >= args.jobs or any(d not in completed for d in needs_of[s.id]):
                            continue
                        if budget is not None and used_threads() + step_thr[s.id][0] > budget:
                            continue
                        if any(outputs_overlap(outs[s.id], outs[o]) for o in running):
                            continue
                        queue.remove(s)
                        start(s)
                        started = True
                    for sid in list(running):
                        code = running[sid]["proc"].poll()
                        if code is None:
                            continue
                        finished = True
                        finish(sid, code)
                        if code != 0 and not args.keep_going:
                            stop_starting = True
                    if stop_starting and not running:
                        break
                    if queue and not running and not started and not finished:
                        print(f"Nothing can start: {[s.id for s in queue]}", file=sys.stderr, flush=True)
                        break
                    now = time.time()
                    if now - last_beat > 30:
                        lock.beat()
                        last_beat = now
                    if args.output_root is not None and running and now - last_sync > args.sync_every_min * 60:
                        mirror.mirror(settle_s=120.0)
                        last_sync = now
                    if running and not finished:
                        time.sleep(POLL_S)
            except KeyboardInterrupt:
                for r in running.values():
                    r["proc"].terminate()
                for r in running.values():
                    try:
                        r["proc"].wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        r["proc"].kill()
                    r["fh"].close()
                    r["rec"].update(status="interrupted", ended_at=_now(), exit_code=None, note="KeyboardInterrupt")
                save_state(state_path, state)
                raise

        prov = provenance_check(state, all_steps, cfg_from_state(state, cfg), repo_root, state_dir / "provenance")
        state["last_provenance_check"] = {"at": _now(), "passed": prov["passed"]}
        save_state(state_path, state)
        write_summary(state, prov, all_steps, state_dir / "rerun_summary.md")
        print(f"[summary] {state_dir / 'rerun_summary.md'} (provenance passed: {prov['passed']})", flush=True)
        any_failed = any(recs.get(s.id, {}).get("status") != "completed" for s in selected)
        if any_failed:
            return EXIT_STEP_FAILED
        return 0 if prov["passed"] else EXIT_PROVENANCE
    except KeyboardInterrupt:
        print("Interrupted; the running steps are marked interrupted and rerun next time.", file=sys.stderr)
        return EXIT_INTERRUPTED
    finally:
        try:
            if session_committed:
                save_state(state_path, state)
        finally:
            if args.output_root is not None and mirror_at_end:
                mirror.mirror()
            lock.release()


def probe_cpu_name(runtime: Mapping[str, Any]) -> str:
    return str(runtime.get("cpu_model") or "unknown CPU")


def runtime_lock(runtime: Mapping[str, Any]) -> dict[str, Any]:
    """What must stay constant across sessions: processors, CPU instruction-set flags and the PyTorch build."""
    return {
        "gpu": runtime.get("gpu_name") if runtime.get("device") == "cuda" else None,
        "cpu_model": runtime.get("cpu_model"),
        "cpu_flags": list(runtime.get("cpu_flags") or []),
        "torch": runtime.get("torch"),
    }


def external_mismatch(ext_state: Mapping[str, Any], used: Sequence[str], *, commit: str, device: str,
                      processors: Mapping[str, Any]) -> list[str]:
    """How the steps ``used`` of another campaign's state file differ from this session in commit, device and processor.

    The commit is the one a step ran at; a step record without it counts with the commit of its campaign.
    """
    if not used:
        return []
    out = []
    for sid in used:
        ran_at = ext_state["steps"][sid].get("git_commit") or ext_state.get("git_commit")
        if ran_at != commit:
            out.append(f"{sid} ran at commit {str(ran_at)[:10]}, not {commit[:10]}")
    ext_device, ext_processors = (ext_state.get("settings") or {}).get("device"), ext_state.get("processors")
    if ext_device != device:
        out.append(f"device {ext_device}, not {device}")
    if ext_processors != processors:
        out.append(f"processors {ext_processors}, not {processors}")
    return out


def cfg_from_state(state: Mapping[str, Any], fallback: RunConfig) -> RunConfig:
    """The run configuration a state file was created with (outputs depend on the seed preset)."""
    s = state.get("settings", {})
    return dataclasses.replace(
        fallback,
        device=s.get("device", fallback.device),
        threads=s.get("threads", fallback.threads),
        seed_preset=s.get("seed_preset", fallback.seed_preset),
        with_controls=bool(s.get("with_controls", fallback.with_controls)),
        extra_args=tuple(sorted((k, tuple(v)) for k, v in (s.get("extra_args") or {}).items())),
    )


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()

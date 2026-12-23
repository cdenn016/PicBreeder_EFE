# Paper 4: Plasticity Frontier and SAE Dark Matter (`plasticity/`)

Code, configs and tests for the Paper 4 continual-editing study on frozen `google/gemma-3-1b-pt` (hook layer 17, Gemma Scope 2 16k SAE) and `google/gemma-2-2b` (hook layer 20, Matryoshka 32k SAE). Author: Robert C. Dennis.

The study asks whether grafts built on SAE atoms (dynamic modular SAE grafts) give a better plasticity-versus-forgetting trade-off than free residual grafts and than published continual-editing baselines (GRACE, WISE, cumulative O-LoRA, LoReFT, LoRA), and whether the part of a residual edit that a sparse SAE cannot express ("dark matter") matters in practice. The registered hypotheses are `P4-H1` (plasticity frontier of SAE grafts), `P4-H2` (dark-matter efficiency and fluency), `P4-H3` (12-task paraphrase and near-miss locality), `P4-H4` (Adam/SGD optimizer flip and gradient-support overlap) and `P4-H5` (cross-SAE coherence and coverage). The edit tasks are small synthetic tasks on small models.

## Status of the results

The Suite C1 to C3 tables, the fluency tables, the hypothesis verdicts, the run-integrity counts and the wall times that this file used to carry were computed before the December 2026 re-run, on memory later found faulty ([`../docs/cpu-nondeterminism_2026-12-09.md`](../docs/cpu-nondeterminism_2026-12-09.md)) and with continuation evaluations that ran a single BF16 pass. They are superseded and have been removed. The current numbers are written by the re-run steps in section 3 into the output folders named there, and those folders are the source of truth. Paper 4 runs in its own campaign after the main one (manifest section "Supplementary campaign (2026-12-10)" in [`../docs/rerun-manifest_2026-12-09.md`](../docs/rerun-manifest_2026-12-09.md)), because the preflight dormancy gate was revised to the conditional identity of Theorem 3 (addendum of 2026-12-10 in [`../docs/stage2-decisions_2026-12-09.md`](../docs/stage2-decisions_2026-12-09.md)). The round-2 review of the Paper 4 claims is section 4 of [`../docs/peer-review_2026-12-10.md`](../docs/peer-review_2026-12-10.md).

## 1. Architecture (`src/llm_efe_picbreeder/plasticity/`)

| Module | Role |
|:--|:--|
| `trigger_routing.py` | Background statistics fit on a fit split only (`fit_layer_background_stats`), the four trigger and key routing families (GRACE cosine ball, LDA key, soft SAE key, hybrid SAE key), and `TokenDecayGate` (exponential token decay of a persistent write). |
| `dynamic_sae_graft.py` | `load_cached_sae` (Gemma Scope 2, Gemma Scope 1, Matryoshka), task-adaptive SAE atom recruitment, `DynamicModularSAEGraft` (`m` atoms per task), and the shared-bank UFR graft used in Suite C3. |
| `kv_residual_graft.py` | `KVFreeResidualGraft` (rank 1 and rank 4 free residual write that shares routing, radius cap and decay with the SAE graft, so the write space is the only difference), and `MultiLayerGraftEnsemble` (L13 + L17 + L22 on Gemma-3-1B). |
| `baselines_p4.py` | Continual-editing baselines: `GRACEAdapter` (nearest-active-key routing, `tau <= 1`), `WISEAdapter` (common-origin masked shards, merged), `ContinualPEFTController` with cumulative O-LoRA (completed task deltas are frozen and kept, new orthogonal `lora_A`), LoRA, and LoReFT. |
| `stress_tasks_p4.py` | Deterministic task suites C1 (6 tasks), C2 (12 tasks with paraphrase and near-miss probes) and C3 (shared-bank stress), and the SHA-256 zero-overlap check `verify_p4_zero_leakage` across train, val, test, paraphrase, near-miss and WikiText-2. |
| `dark_matter_audit.py` | Orthogonal dark-matter decomposition (`cos`, `sin^2`, projected-norm deficit) with the isotropic random-direction null and the excess over it, lift-normalized edit norm, the BF16 evaluation guard (`SafeTailEvaluator`: two-pass consensus and FP32 `lm_head` fallback, with verified and unverified fallbacks counted separately; an outlier that the second pass reproduces is counted under `reproduced_outliers` and, with `evaluation.keep_reproduced_outliers: true`, scored from the first pass), paired sign-flip and Wilcoxon tests, and blind fluency auditors (Pythia-160M and GPT-2). |
| `p4_runner_core.py` | The shared config-driven runner, evaluator and registered hypothesis scorer (`P4-H1` to `P4-H5`). `scripts/run_p4_all_gemma3.py` and `scripts/run_p4_all_gemma2.py` are thin wrappers, so the metrics are computed identically on both models. |

Metric conventions: `CurT1` is mean Top-1 on each task right after it is learned, `FinT1` is mean Top-1 on all tasks after the last task, `Lift` is the current-task lift over the frozen base as computed by the runner, `BWT` is backward transfer, `FgtKL` is final forgetting KL on earlier tasks (nats), and `WikiKL` and `max PPL ratio` measure off-topic WikiText-2 damage. Forgetting magnitude in the hypothesis scorer is $\max(0, -\mathrm{BWT})$ per seed, so positive backward transfer is never counted as forgetting. All SDs are sample SDs (`ddof=1`) over the seeds `[42, 137, 256, 512, 1024]`. With five seeds the smallest two-sided exact sign-flip p-value is 0.0625, so no single comparison can reach p < 0.05 by that test.

Design facts that hold by construction and are checked in code rather than measured. The `*_decay` arms are zero-retrain views of their non-decay arms: their Top-1, Lift and KL summaries are copies (`metrics_copied_from_non_decay_arm`), and only the generated-text fluency is measured with decay. The 4-token decay parity is a structural wiring check (`structural_window_parity_check`): with `s0=3` the decay factor is exactly 1 at every scored position. Splits are disjoint in `(subject or stem, continuation)` across train, val, test, paraphrase, near-miss and WikiText-2, and every near-miss probe contains its declared shared anchor. The baseline corrections (cumulative O-LoRA keeps earlier tasks, WISE shards train from a common frozen origin, GRACE routes by nearest active key with `tau <= 1`, `NaN` in the paired sign-flip test returns `NaN`) are covered by [`tests/test_audit_p3_p4_regressions.py`](tests/test_audit_p3_p4_regressions.py).

## 2. Running the scripts

Run from the repository root (`EFE_Picbreeder/`). The runs use the CPU with BF16 language models, 6 threads from `experiment.num_threads` in the config (`--num-threads` overrides), and `local_files_only=True`, so the models, the SAEs, the Paper 3 Phase 0 artifacts and the Paper 3 Suite B runs (paths in `configs/p4_*.yaml`) must already be present locally. The preflight pins 8 threads in code and takes no arguments.

```bash
export USE_TF=0

# Phase 0 preflight (both models): tail parity, dormancy gate, SHA-256 zero overlap, cross-SAE coverage
python llm_efe_picbreeder/scripts/run_p4_phase0_preflight.py

# Gemma-3-1B (config: llm_efe_picbreeder/configs/p4_gemma3_1b.yaml); --suite all is the default
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite c1 --num-threads 6
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite c2 --num-threads 6
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite c3 --num-threads 6
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite aggregate  # add --summary-dir <folder> or --overwrite if a summary is already there

# Gemma-2-2B (config: llm_efe_picbreeder/configs/p4_gemma2_2b.yaml)
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite c1 --num-threads 6
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite c2 --num-threads 6
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite c3 --num-threads 6
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite aggregate  # likewise

# Tests (root suite and llm_efe_picbreeder suite)
PYTHONPATH="src:llm_efe_picbreeder/src" python -m pytest tests llm_efe_picbreeder/tests -q
```

`--dry-run` checks the config, datasets, SHA-256 overlap, Phase 0 artifacts and Suite A checkpoints without training, and `--seeds 1024` runs a single seed. A stored seed file that would be computed again stops the run before a model is loaded; `--overwrite` replaces it, and `--summary-dir` writes a new summary of stored runs elsewhere. `configs/p4_gemma3_1b_deployed_gate.yaml` and `configs/p4_gemma2_2b_deployed_gate.yaml` train the routed edits through the gate that is used in evaluation, keep outliers that a second pass reproduces, and write to folders of their own; a config without the `evaluation` block replaces such an outlier by the float32 head, as the stored runs did. The log of every task (`steps[*].train_info`) holds the fitted threshold, scale and median of the task's key (`key_tau`, `key_scale`, `key_pos_med`; for the GRACE-style memory the thresholds of all keys so far) and the share of the task's own training tokens that the router opens for it (`pos_route_recall`, reported as `own_token_route_recall`). The routing probe of Suite C2 contains the SAE key without anchors on the base skills, as registered (`pure_sae_soft`), and with them (`pure_sae_soft_t0`). `--resume` reuses a per-seed JSON only when its SHA-256 config and seed fingerprint (stored under `fingerprint`) matches the current config, and a blind-audit JSON only when it was computed from the current per-seed generation files. Continuation evaluations run the BF16 two-pass consensus guard by default; `--force-consensus-evals` also runs the final norm and `lm_head` in FP32 for every continuation evaluation, and `--verify-consensus-seed S` re-runs seed `S` under that policy into `outputs/paper4/p4_*/consensus_verify/` and prints the largest change of Top-1, Lift, BWT and `FgtKL` against the main run. `--controls` (or a `controls:` block in the YAML) turns on the stage 2 controls: random-subspace and norm-matched grafts, router-gated per-task LoRA and LoReFT, validation-based `m` selection, a learning-rate sweep in C3, an empirical dark-matter null and extra generations.

Per-seed raw JSONs go to `outputs/paper4/p4_*/runs/` (git-ignored). Each model's output folder holds `summary.json`, `summary.csv`, `c1_blind_audit.json`, `c2_blind_audit.json`, the `P4_*_REPORT.md` report and `figures/*.png`. Generated figures use the raw experiment names (for example `p4_gemma3_1b`) in their titles. `scripts/run_p4_plasticity_diag.py` is the superseded single-seed diagnostic and is not part of the re-run. Its stored perplexity ratios count padding after short passages as next tokens; `--corrected` leaves it out and writes to `p4_plasticity_diag_corrected`.

## 3. Reproduction through the orchestrator

The supported way to reproduce the Paper 4 results is `scripts/run_all_reruns.py` from the repository root ([root README, section 5](../README.md#5-reproducing-the-experiments)). The Paper 4 steps depend on `s0_p3_phase0` and on the Paper 3 Suite B steps of the same model. `scripts/launch_supplementary.ps1` runs the Paper 4 campaign on `runs/p4_campaign/state.json`, taking those dependencies from the main campaign's state file with `--deps-from-state`; its exact command is in the manifest.

```bash
python scripts/run_all_reruns.py --dry-run
python scripts/run_all_reruns.py --status --state-file runs/p4_campaign/state.json
```

| Item | Step | Script | Output folder (`llm_efe_picbreeder/outputs/paper4/`) | Ten-seed output | Summary and report |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Preflight | `s0_p4_preflight` | `run_p4_phase0_preflight.py` | `p4_phase0_preflight` | | `summary.json`, `PHASE0_PREFLIGHT_REPORT.md` |
| Suites C1 to C3, Gemma-3-1B | `p4_gemma3` | `run_p4_all_gemma3.py` | `p4_gemma3_1b` | `p4_gemma3_1b_10seed` | `summary.json`, `summary.csv`, `P4_*_REPORT.md` |
| Suites C1 to C3, Gemma-2-2B | `p4_gemma2` | `run_p4_all_gemma2.py` | `p4_gemma2_2b` | `p4_gemma2_2b_10seed` | `summary.json`, `summary.csv`, `P4_*_REPORT.md` |

The preflight exits 1 on a NO-GO, and with `--keep-going` the orchestrator then skips both benchmark steps. With `--with-controls` both benchmark steps receive `--controls`.

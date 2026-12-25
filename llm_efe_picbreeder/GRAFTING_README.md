# Paper 3: Evolutionary UFR Adapter Grafting into Frozen LLMs

Code, configs and tests for evolutionary UFR adapter grafting into frozen language models (Author: Robert C. Dennis).

This extension of [`llm_efe_picbreeder`](README.md) grafts a compact evolved sparse Unified Factored Representation (UFR) routing DAG into the mid-layer residual stream of a frozen pretrained transformer (`google/gemma-3-1b-pt` at layer 17 and `google/gemma-2-2b` at layer 20). Every intervention lies in the span $\mathrm{span}(D)$ of a curated, low-coherence basis of $K = 8$ causal SAE decoder atoms, behind a $C^1$ odd deadzone gate and a smooth radial norm cap, so that off-topic inputs are meant to leave the model unchanged. The registered hypotheses `P3-H1` to `P3-H5` test on-manifold safety, off-topic collateral, the EFE observer and modularity (Suite A), the live `UFR+X` forgetting double dissociation (Suite B1), and a six-task continual editing stream (Suite B2).

## Status of the results

The Phase 0, Suite A and Suite B tables, ratios, hypothesis scorecard and Pareto discussion that this file used to carry were computed before the December 2026 re-run, on memory later found faulty ([`../docs/cpu-nondeterminism_2026-12-09.md`](../docs/cpu-nondeterminism_2026-12-09.md)), on code that has since changed (the remediation of the Suite B split leakage, the evaluation guard and the `P3-H1` scoring rule), and on Suite A and Suite B protocols that differed between the two models. They are superseded and have been removed. The re-run uses the unified protocol of [`../docs/stage2-decisions_2026-12-09.md`](../docs/stage2-decisions_2026-12-09.md) (registered budgets, tuned baselines with learning-rate grids, strength-swept CAA and SAE-clamp baselines, the Suite B1 dormancy 2 x 2 ablation); the remaining differences between the Gemma-2 and Gemma-3 scripts are listed in [`../docs/p3-protocol-differences.md`](../docs/p3-protocol-differences.md). The current numbers are written by the re-run steps in section 3 into the output folders named there, and those folders are the source of truth. The round-2 review of the Paper 3 claims is section 3 of [`../docs/peer-review_2026-12-10.md`](../docs/peer-review_2026-12-10.md).

## 1. Architecture (`src/llm_efe_picbreeder/grafting/`)

| Module | Role |
| :--- | :--- |
| [`__init__.py`](src/llm_efe_picbreeder/grafting/__init__.py) | Public exports of the grafting stack. |
| [`tail_runner.py`](src/llm_efe_picbreeder/grafting/tail_runner.py) | `CachedTailRunner` and `CachedPrefixBatch`: cache the frozen prefix residuals $h^{(l)}$ under `torch.no_grad()`, run the differentiable tail layers $L_{l+1}$ to $L_{\text{end}}$, apply the Gemma-2 `final_logit_softcapping`, and support KV-cached grafted generation. |
| [`atom_curator.py`](src/llm_efe_picbreeder/grafting/atom_curator.py) | `CausalOutputAtomCurator` and `fit_two_layer_whitening_and_probes`: curate $K = 8$ causal output-score SAE decoder atoms (logit-lens score, live causal lift and a mutual-coherence bound on $\mu(D)$) and fit frozen two-layer whitening projections. |
| [`sae_span_graft.py`](src/llm_efe_picbreeder/grafting/sae_span_graft.py) | `SAESpanResidualGraft`, `SmoothDeadzoneCap`, `port_graft_genome_to_layerized`, `compute_dormancy_hinge` and `measure_layerized_off_support_awakening`: the SAE-span graft law with the $C^1$ odd deadzone, a backward-only cold-start leaky straight-through estimator, the smooth radial cap, and conversion to `LayerizedDAG`. |
| [`null_anchor_efe.py`](src/llm_efe_picbreeder/grafting/null_anchor_efe.py) | `NullAnchorGraftObserver`, `compute_split_prompt_eot` (`ddof = 0`) and `compute_graft_pragmatic_utility`: a `float64` Loewner-monotone null-anchor sphere BatchBALD observer that scores degenerate zero-perturbation grafts low. |
| [`baselines_graft.py`](src/llm_efe_picbreeder/grafting/baselines_graft.py) | Comparison baselines: `StaticSteeringBaseline` (CAA and SAE clamp), `ConditionalCASTBaseline`, `DenseMLPResidualAdapter`, `RandomSparseMaskControl`, `SphericalLockControl`, `LoReFTAdapter`, `UnconstrainedSoftPromptControl`, `ContinualTailLoRA` and `ContinualOLoRA`. |
| [`benchmark_suites.py`](src/llm_efe_picbreeder/grafting/benchmark_suites.py) | Benchmark builders for Suite A (`A-Test`, `A-Comp`, `A-Off`, 32-item integrity probe), Suite B1 (compatible and incompatible `UFR+X` forgetting double dissociation) and Suite B2 (six-task stream `T1` to `T6`), with the SHA-256 prompt-hash overlap check, BWT, intruder-dimension SVD and external ME-PPL metrics. The hash check does not detect repeated continuations or shared scaffolds; `stage2_controls.audit_leakage_beyond_hashes` reports those. |
| [`p3_suite_a_protocol.py`](src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py) | The one Suite A protocol for both models (`run_suite_a`, parameterized by `SuiteAModelSpec`), including the `P3-H1` to `P3-H3` scorers. |
| [`p3_suite_b_protocol.py`](src/llm_efe_picbreeder/grafting/p3_suite_b_protocol.py) | The shared Suite B protocol choices for both runners: step budgets, the B1 dormancy 2 x 2 ablation and headline cell, one evaluation-guard threshold set, the `P3-H4` and `P3-H5` scoring rules and the baseline tuning procedure. |
| [`stage2_controls.py`](src/llm_efe_picbreeder/grafting/stage2_controls.py) | Stage 2 controls shared by all four Suite scripts: the frozen-base (no-adapter) arm, matched-lift Pareto helpers, `ValidationEarlyStopper`, the beyond-hash leakage audit and the dataset-seed option. |

## 2. Running the scripts

All commands run from the repository root (`EFE_Picbreeder/`) on the CPU; the language models load in BF16. Thread counts come from the YAML (`experiment.num_threads`, 6) unless `--num-threads` is given. The suite scripts take their protocol settings from [`configs/p3_gemma3_1b_full.yaml`](configs/p3_gemma3_1b_full.yaml) and [`configs/p3_gemma2_2b_full.yaml`](configs/p3_gemma2_2b_full.yaml) (`*_full_10seed.yaml` for ten seeds). Phase 0 reads only the seed and the thread count from [`configs/p3_phase0_sanity.yaml`](configs/p3_phase0_sanity.yaml); its other settings are fixed in the script. The commands below are the registered invocations and pass no protocol overrides.

```bash
export USE_TF=0

# Tests
PYTHONPATH="src:llm_efe_picbreeder/src" pytest llm_efe_picbreeder/tests -q

# Phase 0: FP32 tail parity, K = 8 causal atom curation, whitening and live awakening checks (both models)
python llm_efe_picbreeder/scripts/run_p3_phase0_sanity.py --num-threads 6

# Suite A (P3-H1 to P3-H3), one protocol for both models
python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma3.py --num-threads 6
python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma2.py --num-threads 6

# Suite B1 and B2 (P3-H4, P3-H5), warm-started from the Suite A checkpoints of the same model
python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py --num-threads 6
python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py --num-threads 6
```

The corrected reruns of Suite B use [`configs/p3_gemma3_1b_suite_b_v5.yaml`](configs/p3_gemma3_1b_suite_b_v5.yaml) and [`configs/p3_gemma2_2b_suite_b_v6.yaml`](configs/p3_gemma2_2b_suite_b_v6.yaml). They are partial: they run one dormancy cell and three or four arms and take the other arms from the stored registered runs in `outputs/paper3/p3_suite_b_*/runs`, which are not in the repository, so that they stop on a fresh checkout. The commands are in [`docs/rerun-manifest_2026-12-09.md`](../docs/rerun-manifest_2026-12-09.md).

`--resume` reuses a per-seed result only when its stored config, commit and hyperparameter fingerprint match. `--resume-allow-commit-mismatch` also accepts a result that differs in nothing but the commit or uncommitted code, on all four scripts; `--resume-force` (not on the Gemma-2 Suite B script) accepts any. The commit is that of the start of the script. All four scripts stop before a stored seed file or checkpoint is replaced, unless `--overwrite-stored` is given. Both Suite B scripts take `--stage` to run part of the suite (the Gemma-2 script also has `--finalize` and `--reaggregate-only`), `--b1-dormancy-cells` and `--headline-dormancy-cell` for the dormancy ablation, and `--no-eval-fp32-lm-head` to turn off the default FP32 output head in evaluation. Stage 2 controls, all off by default: `--pareto-sweep` (one training run per grid point and arm), `--val-early-stop-all` and `--dataset-seed-follows-run-seed`. The no-adapter arm and the beyond-hash leakage report are always on. See each script's `--help` for the remaining options.

Two scripts make single measurements beside the suites and write to folders of their own. [`scripts/run_p3_cast_gain.py`](scripts/run_p3_cast_gain.py) runs conditional steering of Suite B2 on Gemma-2-2B at the gain of Suite A and, as a check, at the gain of the stored run. [`scripts/measure_p3_loader_properties.py`](scripts/measure_p3_loader_properties.py) measures what the missing attention soft cap and the rounded rotary frequencies do to the unedited models. Both take `--paper3-root` for the stored inputs, `--output-dir`, and `--dry-run`, and both reuse finished units. `scripts/replot_merged_figures.py --suite-b-runs <model>=<folder>` draws the Suite B2 figure from another run folder.

## 3. Reproduction through the orchestrator

The supported way to reproduce the Paper 3 results is `scripts/run_all_reruns.py` from the repository root ([root README, section 5](../README.md#5-reproducing-the-experiments)), which runs the steps below in dependency order on one commit:

```bash
python scripts/run_all_reruns.py --dry-run
python scripts/run_all_reruns.py --device cpu --only s0_p3_phase0 p3_suite_a_gemma3 p3_suite_b_gemma3 p3_suite_a_gemma2 p3_suite_b_gemma2
python scripts/run_all_reruns.py --status --state-file runs/rerun_campaign/state.json
```

| Item | Step | Script | Output folder (`llm_efe_picbreeder/outputs/paper3/`) | Summary and report |
| :--- | :--- | :--- | :--- | :--- |
| Phase 0 atom bank and splits | `s0_p3_phase0` | `run_p3_phase0_sanity.py` | `p3_phase0_sanity` | `summary.json`, `PHASE0_SANITY_REPORT.md` |
| Suite A, Gemma-3-1B | `p3_suite_a_gemma3` | `run_p3_suite_a_gemma3.py` | `p3_suite_a_gemma3_1b` | `summary.json`, `summary.csv`, `blind_gen_audit.json`, `P3_SUITE_A_GEMMA3_REPORT.md` |
| Suite B1 and B2, Gemma-3-1B | `p3_suite_b_gemma3` | `run_p3_suite_b_gemma3.py` | `p3_suite_b_gemma3_1b` | `summary.json`, `summary.csv`, `P3_SUITE_B_GEMMA3_REPORT.md` |
| Suite A, Gemma-2-2B | `p3_suite_a_gemma2` | `run_p3_suite_a_gemma2.py` | `p3_suite_a_gemma2_2b` | `summary.json`, `summary.csv`, `blind_gen_audit.json`, `P3_SUITE_A_GEMMA2_REPORT.md` |
| Suite B1 and B2, Gemma-2-2B | `p3_suite_b_gemma2` | `run_p3_suite_b_gemma2.py` | `p3_suite_b_gemma2_2b` | `summary.json`, `summary.csv`, `P3_SUITE_B_GEMMA2_REPORT.md` |

With `--with-controls` the four Suite steps receive `--pareto-sweep --val-early-stop-all --dataset-seed-follows-run-seed`. Ten-seed runs (`--seed-preset dev5_plus_fresh5`) use the `*_full_10seed.yaml` configs, which write to `p3_suite_a_<model>_10seed` and `p3_suite_b_<model>_10seed` and start Suite B from the ten-seed Suite A checkpoints. They use the corrected settings of Suite B ([`docs/p3-protocol-differences.md`](../docs/p3-protocol-differences.md)), without which P3-H4 cannot be scored; the five-seed `*_full.yaml` configs name the registered ones.

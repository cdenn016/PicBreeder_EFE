# Stage 3 re-run manifest, 2026-12-09

Every result in the four manuscripts was computed while the workstation's memory was running at an unstable overclock profile (see `docs/cpu-nondeterminism_2026-12-09.md`), and most predate one or both remediation commits. This manifest lists what must be re-run, in dependency order, with a wall-time estimate taken from each run's own recorded time. All runs go on one commit with no `--resume`, one process at a time, at the thread counts the scripts already pin (6 to 8).

Estimates scale the recorded wall time by 1.05 for the slower default memory. For Paper 3 and Paper 4 they also scale by 1.3 and 1.5 respectively, because continuation evaluations now run the two-pass consensus guard and an FP32 output head by default. None of the new controls from the peer review (stage 2) is included.

## Shared artifacts first

Artifacts written under the faulty memory are rebuilt before anything that reads them.

| Artifact | Script | Recorded | Estimate |
|---|---|---|---|
| Phase 0 whitening and concept bank (Gemma-3-1B, Gemma-2-2B) | `llm_efe_picbreeder/scripts/run_phase0_sanity.py` | 0.05 h | 0.05 h |
| Paper 3 Phase 0 atom bank and splits | `llm_efe_picbreeder/scripts/run_p3_phase0_sanity.py` | 0.07 h | 0.1 h |
| Paper 4 preflight | `llm_efe_picbreeder/scripts/run_p4_phase0_preflight.py` | 0.01 h | 0.01 h |

## Paper 1 (`efe_picbreeder`)

| Manuscript item | Script | Recorded | Estimate |
|---|---|---|---|
| Table 1, five-regime ablation, 5 seeds | `scripts/run_ablations.py` | 1.0 h | 1.1 h |
| Table 5, orthogonal ablation, 5 seeds | `scripts/run_phase10_ablation.py` | not recorded; about 144,000 evaluations | 1.0 h (rate from cascading) |
| Table 6, scaling 500/1,000/2,000 generations | `scripts/run_branching_efe.py` | 0.13 + 0.74 + 0.91 h | 1.9 h |
| Table 7, cascading vs. flat, 5 seeds | `scripts/run_cascading_exaptation.py` | 1.16 h | 1.2 h |
| Table A5, semantic emergence, 5 seeds | `scripts/run_semantic_emergence.py` | 0.79 h | 0.8 h |
| Table A7, isolated exaptation bursts | `scripts/run_exaptation_bursts.py` | 0.46 h | 0.5 h |
| Picbreeder-basis branching | `scripts/run_picbreeder_basis_branching.py` | 0.52 h | 0.55 h |
| Table 2 and Table A4, Kumar alignment and UFR forgetting | `scripts/run_kumar_alignment.py`, `scripts/run_ufr_forgetting.py` | 0.02 + 0.24 h | 0.3 h |
| Table 3, object UFR | `scripts/run_object_ufr_showdown.py` | 0.03 h | 0.03 h |
| Table A3, weight space | `scripts/run_weight_space_experiment.py` | 0.03 h | 0.03 h |
| Lens and jitter ablation | `scripts/run_phase5_experiments.py` | about 0.25 h | 0.25 h |
| **Paper 1 total** | | | **about 7.7 h** |

Added 2026-12-10 (stage 2 addendum on the twin fit gap): `run_kumar_alignment.py` and `run_object_ufr_showdown.py` now train wide ReLU twins (2 and 4 times the layerized hidden widths, on the existing ReLU-twin schedule; off with `--no-wide-control`, factors with `--wide-factors`) and write `wide_control` and `fit_gap` blocks to `summary.json`, and `run_ufr_forgetting.py` and `run_weight_space_experiment.py` write a `fit_gap` block with unchanged training. A timing of 30 Adam steps at 112 px on 4 threads gave 1.2 to 1.5 times the matched ReLU twin's step time at width 2 and 1.7 to 2.7 times at width 4, so the two wide twins add about 3 to 4 times the matched ReLU twin's training time per genome: from the recorded 2 to 5 min per hero, about 6 to 20 min of worker time per hero, and from the recorded 2 to 18 min per object, about 6 to 70 min per object (an estimate; the wide twins were not trained on real genomes).

## Paper 2 (`llm_efe_picbreeder`)

| Manuscript item | Script | Recorded | Estimate |
|---|---|---|---|
| Track 1 (Table 1) | `run_phase1_track1_ufr.py` | 0.62 h | 0.65 h |
| Observer ablation (Table 3) | `run_phase2_observer_ablation.py` | 4.55 h | 4.8 h |
| SAE and EoT ablation (Table 4) | `run_phase3_sae_eot_ablation.py` | 4.13 h | 4.3 h |
| Deepity cure (Table 5) | `run_phase3b_deepity_cure.py` | 1.52 h | 1.6 h |
| Tier 2 and horizon (Table 8) | `run_phase5b_tier2_and_horizon.py` | 2.02 h | 2.1 h |
| Track 2B DSL (Appendix C) | `run_phase6_track2b_dsl.py` | 1.35 h | 1.4 h |
| Track 3 shared bridge (Table 7), after phase 3b | `run_phase7_shared_bridge.py` | 0.14 h | 0.15 h |
| **Paper 2 total** | | | **about 15 h** |

## Paper 3 (`ufr_adapter_grafting`)

The scripts now run the unified protocol of `docs/stage2-decisions_2026-12-09.md` (registered budgets, tuned baselines with learning-rate grids, CAA and SAE-clamping strength sweeps, the B1 dormancy 2 x 2 ablation). Estimates come from the implementing agents' pass counts and are rough: Suite A per-pass costs were inferred from old timings and are mutually inconsistent between the models.

| Manuscript item | Script | Recorded | Estimate (early stopping; upper bound) |
|---|---|---|---|
| Suite A, Gemma-3-1B | `run_p3_suite_a_gemma3.py` | 1.18 h | 5.1 h; 7.9 h |
| Suite B1/B2, Gemma-3-1B (warm-starts from Suite A) | `run_p3_suite_b_gemma3.py` | 4.81 h | under 11 h |
| Suite A, Gemma-2-2B | `run_p3_suite_a_gemma2.py` | 0.96 h | 4.0 h; 6.0 h |
| Suite B1/B2, Gemma-2-2B | `run_p3_suite_b_gemma2.py` | 3.55 h | under 10.7 h |
| **Paper 3 total** | | | **about 25 to 36 h** |

## Paper 4 (`p4_plasticity_frontier`)

| Manuscript item | Script | Recorded | Estimate |
|---|---|---|---|
| Suites C1 to C3, Gemma-3-1B | `run_p4_all_gemma3.py` | 6.47 h (17 run files) | 10.2 h |
| Suites C1 to C3, Gemma-2-2B | `run_p4_all_gemma2.py` | 6.97 h (17 run files) | 11.0 h |
| **Paper 4 total** | | | **about 21 h** |

`run_p4_plasticity_diag.py` is superseded and is not re-run.

## Total

About 70 to 80 hours of sequential compute at 6 to 8 threads with the unified Paper 3 protocol, before the optional stage 2 controls listed below. Running two scripts at once would shorten that only if each were held to about 4 threads, which roughly doubles each run's time, so the sequential order above is the plan.

## Open before starting

- The stage 2 controls are now implemented (all off by default; see the section below). Their compute is not included in the totals above.
- Hugging Face model files in the local cache were written to disk while the memory was faulty. Their hashes can be checked against the Hub before the LLM runs.
- Paper 3 Suite A is one shared protocol; Suite B shares every protocol choice but keeps two evaluation implementations, sequence lengths, training-seed offsets and T0 LoRA warm-start data that differ between the models. `GRAFTING_README.md` run commands still use removed flags.

## Stage 2 controls: switches and added cost

Every control is off by default; existing configs give the same arms and, except where noted, the same fingerprints. The added cost is stated relative to the recorded runs and has not been measured.

Paper 1. `scripts/run_selector_ablated_ufr.py` (five selector arms, K=3 dense and sparse twins per genome: about five evolution runs per seed plus 7 audits per genome); `run_ablations.py --regimes full_exact_gp baseline_b_asal_knn_jitter` (two more regimes, the exact GP growing as the cube of the archive); `--rank-fidelity-interval k`; `run_cascading_exaptation.py --heldout-critic-model NAME --flat-matched-injection` (one more arm per seed); `run_phase10_ablation.py --heldout-views 4` (on by default, evaluation only); `run_exaptation_bursts.py --budget-matched-controls` (from-scratch runs of upstream plus burst length, possibly thousands of generations); `--seed-preset fresh10|dev5_plus_fresh5`. `run_kumar_alignment.py` and `run_ufr_forgetting.py` still hard-code three seeds.

Paper 2. `--matched-adaptation` on phases 1 and 7 (about 12 times the fixed-rate forgetting suite per edit); `--with-factorial` (9 more Phase 3b runs per seed) and `--with-no-eot` (one more) on Phase 3b; `--export-blind-audit` on phases 3, 3b, 5b and `--import-blind-ratings` on 3b; parity exclusion and EFE-versus-every-control tables are always on. New YAML keys change every Paper 2 config fingerprint. `*_10seed.yaml` presets exist; Phase 3 targets for all ten seeds are given as SAE feature ids in `fixed_single_concept_target_sae_ids`.

Paper 3. The no-adapter row and the beyond-hash leakage report are always on (one extra evaluation per seed). `--pareto-sweep` (one training run per grid point and arm), `--val-early-stop-all`, `--dataset-seed-follows-run-seed`. The Gemma-2 and Gemma-3 scripts still differ; `docs/p3-protocol-differences.md` lists 13 decisions for the author, and two drifts in the current code (Gemma-2 Suite A generation and step defaults, Gemma-3 observer weights read from YAML) change results relative to the reported runs. 10-seed runs overwrite the 5-seed output folders.

Paper 4. `--controls` or a YAML `controls:` block: 4 more arms in C1, 2 in C2, 12 in C3 (learning-rate sweep), validation evaluations on every C1 and C3 arm, an empirical dark-matter null and extra generations. H3 kill 4 is now scored as registered and can change the H3 verdict on existing artifacts.

## How to run it

`scripts/run_all_reruns.py` runs the steps above as one declarative list in dependency order, one process at a time. `--dry-run` prints the plan with estimates and the exact command of every step; `--status` prints progress. The state file (default `outputs/rerun_campaign/state.json`) records for every step its status, start and end time, exit code, log file, git commit, device, PyTorch version and the determinism check that preceded it. A second invocation with the same state file skips completed steps; a step that was running when its session ended reruns from scratch. With `--resume-interrupted` the retry passes the script's own `--resume` instead, only for the scripts whose resume is checked against a fingerprint that contains the git commit (Paper 3 Suite A and Suite B on both models, `run_phase5_experiments.py`, `run_selector_ablated_ufr.py`). The state file is bound to the commit, the device, the processor models and the PyTorch build it was created with; a session that differs in any of them is refused unless an `--allow-...` flag is passed, and every such flag is recorded in the state file. Each session first runs `scripts/check_determinism.py` on every device its pending steps use and stops if any repeat pass differs from the first. It also refuses to start a step whose output folders hold untracked files older than the campaign, because several scripts reuse such files as caches without checking them (for example `run_ufr_forgetting.py` and the Paper 2 extraction caches); locally that means moving the old `outputs/` folders out of the checkout first. After the steps, every completed step's outputs are hashed into a manifest beside the state file and checked for files the step did not write and for provenance records at another commit, and `rerun_summary.md` is written.

Locally: `python scripts/prefetch_assets.py --list` shows the models, SAE files and dataset the steps load; then `python scripts/run_all_reruns.py --device cpu`. On Colab, `notebooks/Rerun_All_Colab.ipynb` mounts Drive, checks out a pinned commit, installs the workstation's library versions, prefetches the assets into `HF_HOME` on Drive (the Gemma licenses must be accepted on Hugging Face and the token stored as the Colab secret `HF_TOKEN`), runs the determinism check and the orchestrator with `--state-file` and `--output-root` on Drive. `--output-root` restores `outputs/` and `llm_efe_picbreeder/outputs/` from Drive into the checkout at the start of a session and mirrors them back after every step and hourly during a step. The output folders are mirrored rather than symlinked to Drive because several scripts refuse or fail on output paths that resolve outside the repository (`run_ablations.py` raises, and most LLM scripts call `relative_to(REPO_ROOT)` on resolved paths).

Two steps are not in the tables above but are inputs of manifest scripts and are gitignored, so the orchestrator rebuilds them first: the 200-generation hero run (`scripts/render_gallery.py --run-hero`, read by `run_ufr_forgetting.py`, `run_kumar_alignment.py`, `run_weight_space_experiment.py` and the Stage 1 audit of `run_semantic_emergence.py`) and the two-seed 100-generation ablation in `outputs/ablations` (read by `run_weight_space_experiment.py` and that audit). Their estimates (0.1 h and 0.2 h) are guesses.

`--device cuda` changes only Paper 1. Its scripts already take `--device`; on CUDA they run under `scripts/launch_deterministic.py`, which sets `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.backends.cudnn.benchmark = False` before the script starts, and they keep the precision their code already has on CUDA: the DINOv2 and CLIP encoders run under BF16 autocast, everything else in FP32. A GPU without BF16 (T4) would fall back to FP16 autocast and is refused unless `--allow-fp16-autocast` is passed. CUDA results differ numerically from CPU results, so all papers must be re-run on one device and one commit and never mixed: within one state file each paper runs on one device, and results from a CUDA campaign must not be combined with results from a CPU campaign or from the workstation. The CUDA path has not been executed on this machine, which has no GPU.

Papers 2, 3 and 4, the shared Phase 0 artifacts and the Paper 4 preflight are CPU-only and run on the CPU even with `--device cuda`: `run_phase0_sanity.py`, `run_p3_phase0_sanity.py`, `run_p4_phase0_preflight.py`, `run_phase1_track1_ufr.py`, `run_phase2_observer_ablation.py`, `run_phase3_sae_eot_ablation.py`, `run_phase3b_deepity_cure.py`, `run_phase5b_tier2_and_horizon.py`, `run_phase6_track2b_dsl.py`, `run_phase7_shared_bridge.py`, `run_p3_suite_a_gemma3.py`, `run_p3_suite_a_gemma2.py`, `run_p3_suite_b_gemma3.py`, `run_p3_suite_b_gemma2.py`, `run_p4_all_gemma3.py` and `run_p4_all_gemma2.py`. None has a device option; they construct models, SAEs, random generators and intermediate tensors on the CPU at about a hundred places, load the language models in BF16 as their documented CPU precision, and the Suite A protocol lives in `grafting/p3_suite_a_protocol.py`, which had uncommitted changes when this path was written.

A Colab CPU runtime with 8 vCPUs (an AMD EPYC with SMT, so 4 physical cores) will be slower than the workstation (12 cores). From core count alone, and as a rough guess: the language-model steps pin 6 to 8 threads, which get a physical core each on the workstation but share 4 cores on Colab, so they take roughly 1.5 to 2 times as long. About 60 percent of the Paper 1 hours pin 3 or 4 threads and are affected little by core count; the rest (the branching, exaptation, UFR-forgetting and phase 5 scripts and the hero run) use PyTorch's default of one thread per core and slow down like the language-model steps. That puts the campaign at roughly 110 to 140 h instead of about 75 h. Clock speed and the instruction set add to this by an amount not estimated here; one indication is that on the workstation a BF16 pass of the determinism stack took 7.9 times as long once the AVX-512 BF16 kernels were disabled, and Colab's EPYC has no AVX-512, while the language models run in BF16.

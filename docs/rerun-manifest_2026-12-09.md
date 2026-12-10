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

Paper 2. `--matched-adaptation` on phases 1 and 7 (about 12 times the fixed-rate forgetting suite per edit); `--with-factorial` (9 more Phase 3b runs per seed) and `--with-no-eot` (one more) on Phase 3b; `--export-blind-audit` on phases 3, 3b, 5b and `--import-blind-ratings` on 3b; parity exclusion and EFE-versus-every-control tables are always on. New YAML keys change every Paper 2 config fingerprint. `*_10seed.yaml` presets exist; Phase 3 needs hand-picked `fixed_single_concept_targets` for the five new seeds.

Paper 3. The no-adapter row and the beyond-hash leakage report are always on (one extra evaluation per seed). `--pareto-sweep` (one training run per grid point and arm), `--val-early-stop-all`, `--dataset-seed-follows-run-seed`. The Gemma-2 and Gemma-3 scripts still differ; `docs/p3-protocol-differences.md` lists 13 decisions for the author, and two drifts in the current code (Gemma-2 Suite A generation and step defaults, Gemma-3 observer weights read from YAML) change results relative to the reported runs. 10-seed runs overwrite the 5-seed output folders.

Paper 4. `--controls` or a YAML `controls:` block: 4 more arms in C1, 2 in C2, 12 in C3 (learning-rate sweep), validation evaluations on every C1 and C3 arm, an empirical dark-matter null and extra generations. H3 kill 4 is now scored as registered and can change the H3 verdict on existing artifacts.

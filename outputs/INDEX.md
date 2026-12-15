# Output index

Results are grouped by paper: Paper 1 under `outputs/paper1/`, Papers 2 to 4 under `llm_efe_picbreeder/outputs/paper2/`, `paper3/` and `paper4/`, and the Phase 0 artifacts that several papers read under `llm_efe_picbreeder/outputs/shared/`. Folder names are the names the scripts, logs, state files and reports use. This table maps each manuscript item to its orchestrator step (`scripts/run_all_reruns.py`) and to the folder each seed preset writes. The registered preset is the seed set of the main campaign; the ten-seed preset is `dev5_plus_fresh5`, run by the supplementary campaign. A folder in italics does not exist on disk. The last column lists the campaigns in which the step completed, from the state files under `runs/`.

Campaign state files and logs written before the reorganization (2026-12-15) record the old flat paths (`outputs/<name>`, `llm_efe_picbreeder/outputs/<name>`), as do the provenance records and reports inside the result folders; the folder name itself is unchanged.

## Shared

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Phase 0 sanity, GPT-2 tier (README command) | `s0_phase0_gpt2` | `llm_efe_picbreeder/outputs/shared/phase0_sanity` |  | main 2026-12-10 |
| Phase 0 whitening and concept bank, Gemma-3-1B | `s0_phase0_gemma3` | `llm_efe_picbreeder/outputs/shared/phase0_sanity_gemma3_1b` |  | main 2026-12-10 |
| Paper 3 Phase 0 atom bank and splits | `s0_p3_phase0` | `llm_efe_picbreeder/outputs/paper3/p3_phase0_sanity` |  | main 2026-12-10 |
| Paper 4 preflight | `s0_p4_preflight` | `llm_efe_picbreeder/outputs/paper4/p4_phase0_preflight` |  | main 2026-12-11 |

## Paper 1

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Hero run (input of UFR forgetting, Kumar, weight space, semantic stage 1) | `p1_hero_run` | `outputs/paper1/hero_run` |  | main 2026-12-10 |
| 2-seed 100-generation ablation (input of weight space and semantic stage 1) | `p1_ablations_legacy` | `outputs/paper1/ablations` |  | main 2026-12-10 |
| Table 1, five-regime ablation | `p1_ablations` | `outputs/paper1/ablations_5seed` | `outputs/paper1/ablations_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Table 1, pixel-surprisal DINOv2 KoLeo in float64 (rerun of that regime only; reproduces every other stored metric except timings) | none (manual) |  | `outputs/paper1/ablations_10seed_pixel_rerun_f64` | manual 2026-12-15 |
| Table 5, orthogonal ablation | `p1_phase10_ablation` | `outputs/paper1/phase10_ablation_5seed` | `outputs/paper1/phase10_ablation_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Table 6, scaling 500 generations | `p1_branching_500` | `outputs/paper1/phase10_branching_500` |  | main 2026-12-10 |
| Table 6, scaling 1,000 generations (ViT-B/16) | `p1_branching_1000` | `outputs/paper1/phase10_branching_vitb16_1000` |  | main 2026-12-10 |
| Table 6, scaling 2,000 generations (ViT-B/16) | `p1_branching_2000` | `outputs/paper1/phase10_branching_vitb16_2000` |  | main 2026-12-10 |
| Table 7, cascading vs. flat | `p1_cascading` | `outputs/paper1/phase12_cascading_5seed` | `outputs/paper1/phase12_cascading_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Table A4, UFR forgetting | `p1_ufr_forgetting` | `outputs/paper1/ufr_forgetting` | `outputs/paper1/ufr_forgetting_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Table A5, semantic emergence | `p1_semantic_emergence` | `outputs/paper1/semantic_emergence_5seed` | `outputs/paper1/semantic_emergence_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Table A7, isolated exaptation bursts | `p1_exaptation_bursts` | `outputs/paper1/phase11_exaptation` |  | main 2026-12-10 |
| Picbreeder-basis branching | `p1_picbreeder_basis` | `outputs/paper1/phase12_picbreeder_basis` |  | main 2026-12-10 |
| Table 2, Kumar alignment | `p1_kumar` | `outputs/paper1/kumar_alignment` | `outputs/paper1/kumar_alignment_10seed` | main 2026-12-10, supplementary 2026-12-15 |
| Table 3, object UFR | `p1_object_ufr` | `outputs/paper1/phase12_object_ufr` |  | main 2026-12-10 |
| Table A3, weight space | `p1_weight_space` | `outputs/paper1/weight_space` | `outputs/paper1/weight_space_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Lens and jitter ablation | `p1_phase5` | `outputs/paper1/phase5` | `outputs/paper1/phase5_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Table A1, observer sanity checks | `p1_sanity_checks` | `outputs/paper1/sanity_checks` |  | main 2026-12-11 |
| RFF-BLR versus exact-GP posterior variance (N = 200 to 2,400) | `p1_rff_vs_exact_gp` | `outputs/paper1/rff_vs_exact_gp` | `outputs/paper1/rff_vs_exact_gp_10seed` (same seed-42 archive and queries as the registered run; values identical) | main 2026-12-11, supplementary 2026-12-12 |
| Stage 2 control: selector-ablated UFR | `p1c_selector_ablated_ufr` |  | `outputs/paper1/selector_ablated_ufr` | selector retry 2026-12-14 |
| Stage 2 control: budget-matched exaptation controls | `p1c_exaptation_budget_matched` |  | `outputs/paper1/phase11_exaptation/budget_matched` | supplementary 2026-12-15 |
| Factored-representation ingredient factorial (pre-registration 2026-12-11) | `p1x_factorial_ufr` | *`outputs/paper1/factorial_ufr`* |  |  |

## Paper 2

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Track 1 (Table 1) | `p2_phase1` | `llm_efe_picbreeder/outputs/paper2/phase1_track1` | `llm_efe_picbreeder/outputs/paper2/phase1_track1_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Observer ablation (Table 3) | `p2_phase2` | `llm_efe_picbreeder/outputs/paper2/phase2_observer` | *`llm_efe_picbreeder/outputs/paper2/phase2_observer_10seed`* | main 2026-12-10 |
| SAE and EoT ablation (Table 4) | `p2_phase3` | `llm_efe_picbreeder/outputs/paper2/phase3_sae_eot` | *`llm_efe_picbreeder/outputs/paper2/phase3_sae_eot_10seed`* | main 2026-12-11 |
| Deepity cure (Table 5) | `p2_phase3b` | `llm_efe_picbreeder/outputs/paper2/phase3b_deepity_cure` | *`llm_efe_picbreeder/outputs/paper2/phase3b_deepity_cure_10seed`* | main 2026-12-10 |
| Tier 2 and horizon (Table 8) | `p2_phase5b` | `llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon` | *`llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon_10seed`*<br>`llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon/runs/gemma2_2b_shared_prep.pt` | main 2026-12-11 |
| Track 2B DSL (Appendix C) | `p2_phase6` | `llm_efe_picbreeder/outputs/paper2/phase6_track2b_dsl` | *`llm_efe_picbreeder/outputs/paper2/phase6_track2b_dsl_10seed`* | main 2026-12-10 |
| Track 3 shared bridge (Table 7) | `p2_phase7` | `llm_efe_picbreeder/outputs/paper2/phase7_shared_bridge` | *`llm_efe_picbreeder/outputs/paper2/phase7_shared_bridge_10seed`* | main 2026-12-10 |

## Paper 3

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Suite A, Gemma-3-1B | `p3_suite_a_gemma3` | `llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b` |  | main 2026-12-11 |
| Suite B1/B2, Gemma-3-1B | `p3_suite_b_gemma3` | `llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b` |  | main 2026-12-11 |
| Suite A, Gemma-2-2B | `p3_suite_a_gemma2` | `llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma2_2b` |  | main 2026-12-11 |
| Suite B1/B2, Gemma-2-2B | `p3_suite_b_gemma2` | `llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma2_2b` |  | Gemma-2 retry 2026-12-12 |

## Paper 4

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Suites C1 to C3, Gemma-3-1B | `p4_gemma3` | `llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b` | *`llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b_10seed`* | main 2026-12-11 |
| Suites C1 to C3, Gemma-2-2B | `p4_gemma2` | `llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b` | *`llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b_10seed`* | Gemma-2 retry 2026-12-12 |

## Folders written outside the orchestrator

| Folder | Contents |
|---|---|
| `outputs/paper1/factorial_ufr_tuning` | NEAT tuning run of the factorial pre-registration (Amendment 2), run by hand before `p1x_factorial_ufr` |
| `outputs/paper1/factorial_ufr_pilot` | Fit-only pilot of the factorial pre-registration (Amendment 1), run by hand; verdict "not comparable" |
| `outputs/_archive/` | Superseded pilot outputs kept for the record (`factorial_ufr_pilot_amendment1_hero_ops`) |

`run_selector_ablated_ufr.py --reaggregate` rewrote `outputs/paper1/selector_ablated_ufr/summary.json` on 2026-12-14 with the float32 sensitivity cap; the version before it is `summary.pre_reaggregate.json`.

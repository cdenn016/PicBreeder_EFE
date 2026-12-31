# Output index

Results are grouped by paper: Paper 1 under `outputs/paper1/`, Papers 2 to 4 under `llm_efe_picbreeder/outputs/paper2/`, `paper3/` and `paper4/`, and the Phase 0 artifacts that several papers read under `llm_efe_picbreeder/outputs/shared/`. Folder names are the names the scripts, logs, state files and reports use. This table maps each manuscript item to its orchestrator step (`scripts/run_all_reruns.py`) and to the folder each seed preset writes. The registered preset is the seed set of the main campaign; the ten-seed preset is `dev5_plus_fresh5`, run by the supplementary campaign. A folder in italics did not exist on disk, or its run had not finished, on the date of this index. The last column lists the campaigns in which the step completed, from the state files under `runs/`. The orchestrator runs the registered protocol. Later runs, among them the corrected ones whose folders the manuscripts now print, are listed in the sections "Runs outside the orchestrator" below, each with its script, its config and the commit in its provenance record ("+" stands for uncommitted changes at the time, "not stored" for a run whose files name no commit, "git history" for a commit read from the history of the checkout because the files name none). Some runs of 27 December used a script or config that was not yet committed; their rows give the recorded commit and, in brackets, the commit that added the file. State of this index: 29 December 2026.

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
| Stage 2 control: selector-ablated UFR | `p1c_selector_ablated_ufr` | `outputs/paper1/selector_ablated_ufr` (holds the ten-seed run of December 2026) | *`outputs/paper1/selector_ablated_ufr_10seed`* | selector retry 2026-12-14 |
| Stage 2 control: budget-matched exaptation controls | `p1c_exaptation_budget_matched` | `outputs/paper1/phase11_exaptation/budget_matched` (holds the ten-seed run of December 2026) | *`outputs/paper1/phase11_exaptation_10seed/budget_matched`* | supplementary 2026-12-15 |
| Factored-representation ingredient factorial (pre-registration 2026-12-11) | `p1x_factorial_ufr` | *`outputs/paper1/factorial_ufr`* |  |  |

### Runs outside the orchestrator

All folders lie under `outputs/paper1/`. Reruns that had not been made on 25 December 2026 are in italics; their commands are in `docs/rerun-manifest_2026-12-09.md`, section "Corrected reruns (2026-12-23)".

| Folder | Contents | Script | Commit |
|---|---|---|---|
| `knn_clone_control_10seed` | Seven selectors with elite copies barred from selection: the main selector table and its curves | `run_knn_clone_control.py`, `eval_knn_clone_control_final_population.py`, `analyze_knn_clone_control.py` | 387e757+ |
| `phase10_ablation_10seed_barred` | Orthogonal ablation with elite copies barred | `run_phase10_ablation.py --bar-elite-copies` | e42caa9 |
| `phase10_ablation_10seed_barred_analysis` | Its archive spacing and held-out critic | `score_ablation_heldout.py` | e42caa9+ |
| `phase12_cascading_10seed_heldout` | Cascading archives scored with a held-out critic | `score_cascading_heldout.py` | 1fcb6a9+ |
| `phase11_exaptation_heldout`, `phase11_exaptation_heldout_b32` | Budget-matched bursts scored with a held-out critic (CLIP ViT-B/16 and ViT-B/32) | `score_bursts_heldout.py` | 4772d92, 4772d92+ |
| `forced_choice_10seed` | Forced choice among the 64 names on niche leaders and random-parent pictures | `score_names_forced_choice.py` | 3783349 |
| `uniform_random_barred_10seed` | Uniform random parents with elite copies barred | `run_shift_penalty_control.py --arms rff_blr_reference uniform_random_barred` | 3783349 |
| `uniform_random_barred_one_parent_10seed` | The same with genes of one parent only, so that the networks stay as small as under RFF-BLR; `archive_analysis_*.json` compares the archives | `run_shift_penalty_control.py`, `configs/reruns/uniform_random_barred_one_parent.yaml`; `score_random_parent_archives.py` | 108c253, 06088b6 |
| `replay_random_parents.json` | Replay of the random-parent runs from their logs | `replay_random_parents.py` | 108c253 |
| `shift_penalty_control_10seed` | What the shift penalty measures and removes | `run_shift_penalty_control.py`, `measure_shift_penalty_variants.py`, `analyze_shift_penalty_control.py` | 387e757+ |
| `lineage_logging_10seed` | Every individual of the ten RFF-BLR runs, and the offspring statistics | `run_lineage_logging.py`, `analyze_lineage_heritability.py` | 8a9c761+ |
| `efe_offspring_10seed` | Selector that scores the expected free energy of offspring | `run_efe_offspring.py`, `analyze_efe_offspring.py` | 8a9c761+ |
| `efe_offspring_10seed_single_view_noise` | The two arms with elite copies barred (`efe_offspring`, `efe_novelty_only`), with the observer's `offspring_single_view_noise` setting on, ten seeds each. The final populations were not evaluated separately (no `final_population_eval.json`) | `run_efe_offspring.py --single-view-noise`, `analyze_efe_offspring.py --efe-dir` | f1e8914 |
| `rff_saturation` | Random features against the exact kernel on the logged runs | `analyze_rff_saturation.py` | 387e757+ |
| `phase10_branching_vitb16_1000_exact` | The 1,000-generation run `phase10_branching_vitb16_1000` again with the exact kernel, one seed, run on 28 December 2026. The `output_dir` in its `config.json` still names the stored folder; that is only a label | `run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --epistemic-kernel exact --device cpu --threads 8`; reading rule in `docs/supplementary-measurements_2026-12-24.md` | 825e235 (git history) |
| `semantic_emergence_10seed_f64` | Ten-seed semantic emergence with KoLeo in float64; the gallery of the three regimes reads it | `run_semantic_emergence.py` | not stored |
| `semantic_emergence_10seed_barred` | The three regimes with elite copies barred, ten seeds, run on 28 December 2026. Resumed after an interruption; only the fixed goal at seed 6067 ran again | `run_semantic_emergence.py --seed-preset dev5_plus_fresh5 --bar-elite-copies --skip-stage1 --threads 4 --device cpu`; reading rule in `docs/reading-rules_2026-12-28.md` | 423827b (git history) |
| `selector_ablated_ufr_dense_v2` | Genomes of five selectors against dense twins: the selector table, whose counts of sparse twins come from `selector_ablated_ufr` | `run_selector_ablated_ufr.py --no-sparse` | c748737 |
| *`selector_ablated_ufr_dense_lr1e-4`* | The same audit with masked fine-tuning at 1e-4 | `run_selector_ablated_ufr.py`, `configs/reruns/selector_ablated_ufr_lr1e-4.yaml` | |
| `selection_growth_factorial` | Selection-versus-growth factorial (pre-registration 2026-12-15), RGB | `run_selection_growth_factorial.py`, `analyze_selection_growth_factorial.py` | c748737 |
| `selection_growth_factorial_pilot`, `selection_growth_factorial_pilot2` | Its pilots | `run_selection_growth_factorial.py --pilot` | 1fcb6a9+ |
| `selection_growth_factorial_hsv`, `selection_growth_factorial_rgb_lr1e-4`, `selection_growth_factorial_rgb_one_parent` | The factorial in HSV, with fine-tuning at 1e-4, and its drift cell with genes of one parent only (its `analysis.json` puts that cell into the RGB run) | `run_selection_growth_factorial.py` with the config of the same name in `configs/reruns/`; `analyze_selection_growth_factorial.py` | 108c253 |
| `factorial_forgetting_repeated` | Fine-tuning of the stored factorial repeated, with the drift outside the edited half | `repeat_factorial_forgetting.py` | 06088b6 |
| `rconstruct_twins` | Dense twins of the factorial's random networks | `run_rconstruct_twins.py` | 7c7f9b9 |
| `twin_fit` | Twin comparisons over a range of fit limits; `twin_fit_2026_12_24` holds them with live units under the corrected rule, and `twin_fit_2026-12-27` repeats the analysis with the code of 27 December | `analyze_twin_fit.py` | d98c1f8+, 06088b6, f1e8914 |
| `picbreeder_positive_control` | Five proxies on the three released Picbreeder networks | `run_picbreeder_positive_control.py`, `analyze_picbreeder_positive_control.py` | 8a9c761+ |
| `picbreeder_positive_control_lr1e-4` | The same with masked fine-tuning at 1e-4 | `run_picbreeder_positive_control.py`, `configs/reruns/picbreeder_positive_control_lr1e-4.yaml` | 108c253 |
| `human_bred_control`, `human_bred_extras` | Proxies on 150 human-bred networks and their nulls. The genomes are not redistributed | `run_human_bred_control.py`, `describe_human_bred_extras.py` | e42caa9, e42caa9+ |
| `cyclic_forgetting` | Weight sweeps and cyclic fine-tuning of heroes, random graphs and Picbreeder networks | `run_cyclic_forgetting.py`, `analyze_cyclic_forgetting.py` | c451263, 6e193ea |
| `cyclic_forgetting_live_tasks` | The one rewiring whose task was a link of weight zero, with another task; `analysis.json` is the whole analysis with its two units replaced | `run_cyclic_forgetting.py --stage forget`, `configs/reruns/cyclic_forgetting_live_tasks.yaml`; `analyze_cyclic_forgetting.py --replace-units` | 108c253, 902b9ac |
| `cyclic_forgetting_human_bred` | Cyclic fine-tuning of the human-bred networks | `run_cyclic_forgetting.py --group human_bred --graph-only`, `analyze_human_bred_forgetting.py` | e42caa9 |
| `live_unit_recount/rows.json` | Live units of all stored audits under one rule | `recount_live_units.py` | 108c253 |
| `m1_selector_searches` | Run M1 of the measurement study, 29 December 2026: 50 searches with the elite copies barred, seeds 30001 to 30050, and one network of each against rewirings and growths of its own parts. All checks pass. By the rule, whether these networks lead their own rewirings is undecided | `run_searched_network_control.py` (PicBreeder_EFE#83); reading rule in `docs/reading-rules_2026-12-28_m1-m2.md` | 47dc8e0 |
| `m2_degree_rewirings` | Run M2: the 150 human-bred and three released networks against rewirings that keep every node's in- and out-degree. All checks pass. By the rule, the lead of the bred networks over this null is supported | `run_degree_preserving_control.py` (PicBreeder_EFE#83); reading rule in `docs/reading-rules_2026-12-28_m1-m2.md` | 47dc8e0 |
| `m3_one_count_rule` | Run M3: distinct activation maps counted under one rule in the image and concept networks and their dense twins. This is the registered outcome: the image networks have fewer distinct maps per live unit than their SGD twins, which repeats a known value; the concept networks and the rewiring reading are not read, because check 1 failed on graphs without a hidden unit | `run_one_count_rule.py` (PicBreeder_EFE#83); reading rule in `docs/reading-rules_2026-12-29_m3.md` | 47dc8e0 |
| `m3_one_count_rule_after_outcome` | The stored counts of M3 read again with a check changed after the outcome, so that a stored zero on a graph without a hidden unit counts as returned. The concept networks then have fewer distinct maps per live unit than their SGD twins, and the rewiring reading is undecided. Nothing is counted or trained again, and the registered outcome stands | `run_one_count_rule.py --stage analyze --empty-graphs-return-zero` (PicBreeder_EFE#83) | 1a84ad1 |
| `m6_picture_matched_rewirings` | Run M6 of the measurement study, 30 December 2026: the 150 human-bred and three released networks against rewirings that draw much the same picture. All checks pass. By the rule, the claim that the bred networks lead these rewirings is refuted, since the upper limit of the interval lies just below the 0.2 that the rule set; the interval also lies above zero, and the rule lets the refutation win | `run_picture_matched_control.py`; reading rule in `docs/reading-rules_2026-12-30_m6.md` | 7b58694 |
| `m7_lineage_depth` | Run M7: human-bred pictures bred on through further sessions against founding pictures, each against rewirings of itself. All checks pass. By the rule, whether pictures bred on lead by more is undecided | `run_lineage_depth_control.py`; reading rule in `docs/reading-rules_2026-12-30_m7.md` | 10bf5c1 |
| `m8_random_selection` | Run M8: networks bred with every choice drawn at random, from three runs of the picbreeder-vlm archive of Earle et al., each against rewirings and growths of its own parts. All checks pass. By the rule, it is supported that they lead their own rewirings. The genomes are not redistributed | `run_random_selection_control.py`; reading rule in `docs/reading-rules_2026-12-30_m8.md` | c0afbaf |
| `threshold_sensitivity` | The counts of distinct maps of every graph set of the measurement paper again at correlation thresholds 0.90 to 0.999, with the composite leads and twin gaps at each. Described, after all outcomes; no verdict rests on it | `run_threshold_sensitivity.py` | d6d0639 |
| `manuscript_figures` | Figures of the manuscript | `replot_paper1_figures.py` | |

## Paper 2

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Track 1 | `p2_phase1` | `llm_efe_picbreeder/outputs/paper2/phase1_track1` | `llm_efe_picbreeder/outputs/paper2/phase1_track1_10seed` | main 2026-12-10, supplementary 2026-12-12 |
| Observer ablation | `p2_phase2` | `llm_efe_picbreeder/outputs/paper2/phase2_observer` | *`llm_efe_picbreeder/outputs/paper2/phase2_observer_10seed`* | main 2026-12-10 |
| SAE and EoT ablation | `p2_phase3` | `llm_efe_picbreeder/outputs/paper2/phase3_sae_eot` | *`llm_efe_picbreeder/outputs/paper2/phase3_sae_eot_10seed`* | main 2026-12-11 |
| Deepity cure | `p2_phase3b` | `llm_efe_picbreeder/outputs/paper2/phase3b_deepity_cure` | *`llm_efe_picbreeder/outputs/paper2/phase3b_deepity_cure_10seed`* | main 2026-12-10 |
| Tier 2 and horizon | `p2_phase5b` | `llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon` | *`llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon_10seed`*<br>`llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon/runs/gemma2_2b_shared_prep.pt` | main 2026-12-11 |
| Track 2B DSL | `p2_phase6` | `llm_efe_picbreeder/outputs/paper2/phase6_track2b_dsl` | *`llm_efe_picbreeder/outputs/paper2/phase6_track2b_dsl_10seed`* | main 2026-12-10 |
| Track 3 shared bridge | `p2_phase7` | `llm_efe_picbreeder/outputs/paper2/phase7_shared_bridge` | *`llm_efe_picbreeder/outputs/paper2/phase7_shared_bridge_10seed`* | main 2026-12-10 |

### Folders that the manuscript prints

The rows above, Track 1 excepted, are superseded: the manuscript prints the folders of the second column. The third column names the config with which the script of the step was run, all in `llm_efe_picbreeder/configs/`. All folders lie under `llm_efe_picbreeder/outputs/paper2/`.

| Manuscript item | Printed folder | Config | Commit |
|---|---|---|---|
| Track 1, structure and forgetting | `phase1_track1_10seed` | `tier1_gemma3_1b_track1_10seed.yaml` | supplementary campaign |
| Track 1, random rewirings | `phase1_track1_random_graphs` | `track1_random_graphs.yaml` (`run_track1_random_graphs.py`) | 3783349 |
| Observer comparison | `phase2_observer_corrected` | `phase2_observer_ablation_corrected.yaml` | 9400c47 (run log) |
| Comparison of scores | `phase3_sae_eot_corrected` | `phase3_sae_eot_ablation_corrected.yaml` | 9400c47 (run log) |
| Generators, template arms | `phase3b_templates_corrected` | `phase3b_templates_corrected.yaml` | 9400c47 |
| Generators, language-model arms; edits and transfer | `phase3b_deepity_cure_l8`, copied into `phase3b_templates_corrected` | `phase3b_deepity_cure_l8.yaml` | 8a9c761 |
| Mutator with and without selection | `phase3b_selection_null` (arms `A`, `B`, `D1`, `D2`; `C` is corpus text) | `phase3b_selection_null_{A,B,D1,D2}.yaml` with `--arms llm_mut_flat_efe --skip-phase5`; `score_corpus_null.py`; `analyze_selection_null.py` | e42caa9 |
| Longer horizon and the two dictionaries | `phase5b_tier2_and_horizon_l8` | `phase5b_tier2_and_horizon_l8.yaml` | not stored |
| Track 2B | `phase6_track2b_dsl_full_input` | `phase6_track2b_dsl_full_input.yaml` | 9400c47 (run log) |
| Track 3 | `phase7_shared_bridge_learned_edits` | `phase7_shared_bridge_learned_edits.yaml` | 9400c47 |

### Other runs outside the orchestrator

| Folder | Contents | Config or script | Commit |
|---|---|---|---|
| `phase2_observer_l8`, `phase6_track2b_dsl_l8` | Runs of 18 December with a held-out null set in the audits, printed before the corrected runs; logs in `l8_rerun_logs` | the `*_l8.yaml` config of each phase | not stored |
| `phase7_shared_bridge_u1u2_rerun` | Track 3 run of 15 December, printed before the corrected run | its own `config.yaml` | c61e8f7 |
| `phase3_delta_comp_printed_words` | Emergence margin of the stored Phase 3 texts against all words that a text prints | `rescore_paper2_stored_runs.py composition` | 9400c47 (run log) |
| `phase6_track2b_dsl_random_full_budget` | Random programs with as many evaluations as a search; run files without a summary, and copies of the cascading runs of `phase6_track2b_dsl_full_input` | `phase6_track2b_dsl_random_full_budget.yaml` | 108c253 (run log) |
| `phase3_sae_eot_native_archives` | The two curated arms audited on the archives they kept | `phase3_sae_eot_ablation_native_archives.yaml` | 108c253 |
| `phase6_track2b_dsl_full_input_sweeps_by_execution` | Constant sweeps of Track 2B judged by execution, without the length penalty | `rescore_track2b_constant_sweeps.py` | 06088b6 |
| `transfer_heldout_null` | Transfer scores against passages that took no part in the fit of the probes | `remeasure_paper2_audits.py transfer` | 06088b6 |
| `token_swap_pools` | Random token swaps with 20 pools of tokens | `remeasure_paper2_audits.py token-swaps` | 06088b6 |
| `phase7_shared_bridge_equal_learning` | Track 3 edits read at equal learning, and the XOR edit on learned channels | `run_track3_equal_learning.py`, `phase7_shared_bridge_equal_learning.yaml` | 06088b6 |
| `rotary_rounding` | Effect of rounding the rotary frequencies of the teacher to bfloat16 | `measure_rotary_rounding.py` | 06088b6 |
| `phase2_observer_judge_whole_prompt` | The language-model judge with a prompt that keeps its rubric, and the arm with frozen whitening as reference; these two arms only, five seeds, run on 28 December 2026 | `phase2_observer_ablation_judge_whole_prompt.yaml`; reading rule in `docs/supplementary-measurements_2026-12-24.md` | 825e235 |
| `phase3_sae_eot_null_active_nodes` | Full score and template null, with the null matched on the active nodes of the archived texts; these two arms only | `phase3_sae_eot_ablation_null_active_nodes.yaml` with `--regimes full_curated_sae_eot random_madlibs_null` | f1e8914 (config: 1780c68) |
| `phase3b_edits_common_start` | Continual edits on the texts of `phase3b_templates_corrected`, no new search. `continual_edit_stored_setting.json` and `continual_edit_common_start.json`: the text library from the target text and from the neutral sentence of the other methods | `run_edits_common_start.py` | f1e8914 (script: 1780c68) |
| `phase3b_edits_common_start`, second run | `continual_edit_common_start_35_tries.json` and `continual_edit_direct_restarted.json`: the library and direct evolution, both from that sentence with 35 new texts per edit | `run_edits_common_start.py --settings common_start_35_tries direct_restarted` | 4466ddc |
| `phase7_shared_bridge_learned_edits_repeat` | The unmodified Track 3 network of `phase7_shared_bridge_learned_edits` run again, for comparison with the ablations below | `run_phase7_shared_bridge.py`, `phase7_shared_bridge_learned_edits_repeat.yaml` | f1e8914 (config: 1780c68) |
| `phase7_shared_bridge_learned_edits_ablate_<name>`, `<name>` = `curriculum`, `floor_term`, `split_halves`, `sampled_parents`, `connection_cost`, `residual_pca_inputs` | Track 3 without one component, or with PCA inputs; one folder per name | `run_phase7_shared_bridge.py`, `phase7_shared_bridge_learned_edits.yaml` with `--ablate <name>` | f1e8914 |
| `phase7_shared_bridge_learned_edits_ablate_novelty_bonus` | Track 3 without the novelty bonus | `run_phase7_shared_bridge.py`, `phase7_shared_bridge_no_novelty_learned_edits.yaml` | f1e8914 (config: 4466ddc) |
| `phase7_shared_bridge_unevolved_sparse` | The three edits of Track 3 in sparse networks that were not evolved: pruned networks, and the evolved wiring with new weights | `run_track3_unevolved_sparse.py`, `track3_unevolved_sparse.yaml` | f71b4de (script: 32c2b0b) |
| `phase7_shared_bridge_unevolved_sparse_all_connections` | The same, with pruned networks that may keep every connection that reaches an output of the router; added after the result of the first was known | `run_track3_unevolved_sparse.py`, `track3_unevolved_sparse_all_connections.yaml` | f71b4de (script: 32c2b0b) |
| *`phase5b_tier2_and_horizon_reserved_null`* | Phase 5b with a reserved null set | `phase5b_tier2_and_horizon_reserved_null.yaml` | |
| `manuscript_figures` | Figures of the manuscript | `replot_paper2_figures.py` | |

## Paper 3

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Suite A, Gemma-3-1B | `p3_suite_a_gemma3` | `llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b` | *`llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b_10seed`* | main 2026-12-11 |
| Suite B1/B2, Gemma-3-1B | `p3_suite_b_gemma3` | `llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b` | *`llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b_10seed`* | main 2026-12-11 |
| Suite A, Gemma-2-2B | `p3_suite_a_gemma2` | `llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma2_2b` | *`llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma2_2b_10seed`* | main 2026-12-11 |
| Suite B1/B2, Gemma-2-2B | `p3_suite_b_gemma2` | `llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma2_2b` | *`llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma2_2b_10seed`* | Gemma-2 retry 2026-12-12 |

### Runs outside the orchestrator

All under `llm_efe_picbreeder/outputs/paper3/`.

| Folder | Contents | Config or script | Commit |
|---|---|---|---|
| `p3_suite_b_gemma3_1b_v5`, `p3_suite_b_gemma2_2b_v6` | Suite B with corrected controls; partial reruns that keep the other arms of the stored registered runs | `p3_gemma3_1b_suite_b_v5.yaml`, `p3_gemma2_2b_suite_b_v6.yaml` | 108c253 |
| `p3_cast_gain_gemma2_2b` | Conditional steering of Suite B2 on Gemma-2-2B at the gain that Suite A calibrated | `run_p3_cast_gain.py` | 06088b6 |
| `p3_cast_gain_gemma2_2b_bos` | The stored texts of `p3_cast_gain_gemma2_2b` scored again under Pythia-160M and GPT-2 with a start token before the text; nothing is generated or trained. It reproduces the four perplexities of conditional steering that the merged draft prints | `run_p3_cast_gain.py` with the copy of `p3_gemma2_2b_full.yaml` in the folder, which adds `suite_b2.external_ppl_bos: true` | 7dcc563 |
| `p3_loader_properties` | Effect of the attention soft cap and of the rotary rounding on the unedited models | `measure_p3_loader_properties.py` | 06088b6 |
| `p3_suite_a_fp32_labelfree` | The stored grafts, dense networks and gate of Suite A scored again in float32 on both models, beside static steering that is not told the skill; nothing is trained. `atom_breakdown_*.json` holds the lift of each SAE atom alone, `EXTRA_READINGS.md` the readings added after the run | `eval_suite_a_fp32.py`, `run_suite_a_atom_breakdown.py`; reading rules in `docs/reading-rules_2026-12-27.md` | ffc4fca+ (scripts: 829d50c) |
| `p3_suite_b_gemma2_2b_v5_b1`, `p3_suite_b_gemma2_2b_pilot_fp32` | Suite B1 on Gemma-2-2B with a float32 output head (four seeds; seed 42) | `run_p3_suite_b_gemma2.py --stage b1` | 7a4deaa and c451263; fc5466e |
| `p3_suite_a_gemma3_1b_pilot_v4`, `p3_suite_a_gemma2_2b_pilot_v4`, `p3_suite_a_gemma2_2b_pilot_v5` | One-seed pilots of the matched-lift design of 20 December | `run_p3_suite_a_*.py` | 8a9c761 |
| `p3_11_fp32_floor_test_gemma2.json`, `.log` | Precision floor of the steering baselines | | not stored |
| `manuscript_figures` | Figures of the manuscript | `replot_merged_figures.py` | |

## Paper 4

| Manuscript item | Step | Registered preset | Ten-seed preset | Completed in |
|---|---|---|---|---|
| Suites C1 to C3, Gemma-3-1B | `p4_gemma3` | `llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b` | *`llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b_10seed`* | main 2026-12-11 |
| Suites C1 to C3, Gemma-2-2B | `p4_gemma2` | `llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b` | *`llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b_10seed`* | Gemma-2 retry 2026-12-12 |

### Runs outside the orchestrator

All under `llm_efe_picbreeder/outputs/paper4/`.

| Folder | Contents | Config or script | Commit |
|---|---|---|---|
| `p4_gemma3_1b_rescored`, `p4_gemma2_2b_rescored` | The stored registered runs scored again; nothing is trained | `run_p4_all_*.py --suite aggregate --summary-dir` | 9400c47 (run log) |
| `p4_gemma3_1b_deployed_gate`, `p4_gemma2_2b_deployed_gate` | Suites C1 and C2 with the routed arms trained through the gate they are evaluated with | `p4_gemma3_1b_deployed_gate.yaml`, `p4_gemma2_2b_deployed_gate.yaml` | 9400c47 (run log) |
| `p4_gemma3_1b_radius_control`, `p4_gemma2_2b_radius_control` | The control of P4-H1 with a larger radius and a gain that follows it. On Gemma-2-2B a check failed, and its outcome is not read | `p4_gemma3_1b_radius_control.yaml`, `p4_gemma2_2b_radius_control.yaml` | 06088b6 |
| `p4_gemma2_2b_radius_control_gain2` | The larger-radius control on Gemma-2-2B with twice the gain, five seeds. Every check holds, so this level is read and gains 4 and 8 were not run | `p4_gemma2_2b_radius_control_gain2.yaml`; reading rules in `docs/reading-rules_2026-12-27.md` | ffc4fca+ (config: 829d50c) |
| `p4_equal_gain` | Recruited span against an unconfined edit at equal gain, two seeds per model | `run_p4_equal_gain.py` with `p4_equal_gain_*.yaml`, `analyze_p4_equal_gain.py` | 3783349 |
| `p4_equal_gain_reanalysis` | The stored runs of `p4_equal_gain` analyzed again into a new folder, so that the second reading of the merged draft, whose rule was changed after the outcome, has a stored file. The registered lines are unchanged | `analyze_p4_equal_gain.py --out` | 7dcc563 |
| `p4_equal_gain_attribution_check` | Twelve stored units per model of `p4_equal_gain` computed again before experiment E1; they return the stored lifts and KL values exactly | `run_p4_equal_gain.py --arms span64 free_r4 --seeds 42 --suites c1 --output-root` with `p4_equal_gain_*.yaml` | ea90586 |
| `p4_equal_gain_attribution` | Experiment E1: the span of 64 atoms chosen by the gradient of the task loss instead of by activation, two seeds per model, against the stored unconfined edit at equal gain. All checks pass; by the rule, twofold protection at equal gain is refuted for these atoms as well | `run_p4_equal_gain.py` with `p4_equal_gain_attribution_*.yaml`, `analyze_p4_equal_gain_attribution.py`; reading rule in `docs/reading-rules_2026-12-28_e1.md` | ea90586 |
| `p4_equal_gain_smallgain` | Experiment E2: unconfined edit, activation span and attribution span at one tenth of the rate of the edits, 140 and 112 steps, seed 42, read at small gains with nothing interpolated. Check 3 (test lifts at the read snapshots within 0.1 nats) failed; the cause, the unconfined edit being read further above the level, favors protection. By the rule, twofold protection of the attributed span at small gains is refuted | `run_p4_equal_gain.py` with `p4_equal_gain_smallgain_*.yaml`, `analyze_p4_equal_gain_smallgain.py`, `diagnose_p4_smallgain_check3.py`; reading rule in `docs/reading-rules_2026-12-28_e2.md` | dbdfa4d |
| `p4_equal_gain_preservation_check` | Twelve stored units per model (`free_r4` of `p4_equal_gain`, `span64_attr` of `p4_equal_gain_attribution`) computed again before experiment E3; they return the stored lifts and KL values exactly | `run_p4_equal_gain.py --arms free_r4 span64_attr --seeds 42 --suites c1 --output-root` with `p4_equal_gain_*.yaml` | 0ecdaf5 |
| `p4_equal_gain_preservation` | Experiment E3: the unconfined edit and the attributed span each trained with a KL loss that preserves outputs on off-topic text, two seeds per model, at equal gain. All checks pass; by the rule, twofold protection is refuted with the loss on both edits | `run_p4_equal_gain.py` with `p4_equal_gain_preservation_*.yaml`, `analyze_p4_equal_gain_preservation.py`; reading rule in `docs/reading-rules_2026-12-29_e3.md` | 0ecdaf5 |
| `p4_rate_grid` | Experiment E4: the stopped stream with every edit's rate chosen on validation data, four edits, both models, eight new splits. All checks pass; by the rule, twofold protection is undecided, and all four edits are marked as mostly at an end of the rate grid | `run_p4_rate_grid.py` with `p4_rate_grid_*.yaml`; reading rule in `docs/reading-rules_2026-12-29_e4.md` | a369661 |
| `p4_equal_gain_span_controls_check` | Six stored units per model (`span64_attr` of `p4_equal_gain_attribution`) computed again before experiment E6; they return the stored lifts and KL values exactly | `run_p4_equal_gain.py --seeds 42 --suites c1 --output-root` with `p4_equal_gain_attribution_*.yaml` | 10bf5c1 |
| `p4_equal_gain_span_controls` | Experiment E6: spans of 64 principal components of the background and of 64 random directions against the span of SAE atoms chosen by the gradient, two seeds per model, at equal gain. All checks pass; by the rule, it is supported that the SAE span changes less than either | `run_p4_equal_gain.py` with `p4_equal_gain_span_controls_*.yaml`, `analyze_p4_equal_gain_span_controls.py`; reading rule in `docs/reading-rules_2026-12-30_e6.md` | 10bf5c1 |
| `p4_equal_gain_followups_check` | Twelve stored units per model (`span64_attr` of `p4_equal_gain_attribution` and `free_r4` of `p4_equal_gain`) computed again before experiments E7 and E8; they return the stored lifts and KL values exactly | `run_p4_equal_gain.py --arms free_r4 span64_attr --seeds 42 --suites c1 --output-root` with `p4_equal_gain_*.yaml` | b61d7be |
| `p4_equal_gain_gradient_span` | Experiment E7: the 64 leading directions of the task gradient against the SAE span chosen by the gradient, two seeds per model, at equal gain. Check 3 (test lifts within 0.1 nats) failed; its cause, found after the outcome, works against the claim, and with it the claim that the SAE span changes less is supported. That holds on Gemma-3-1B and not on Gemma-2-2B | `run_p4_equal_gain.py` with `p4_equal_gain_gradient_span_*.yaml`, `analyze_p4_equal_gain_followups.py e7`, `diagnose_p4_gradient_span_check3.py`; reading rule in `docs/reading-rules_2026-12-30_e7.md` | b61d7be (diagnosis: 02c23ba) |
| `p4_equal_gain_span_size` | Experiment E8: spans of 16, 256 and 1024 atoms chosen by the gradient against the unconfined edit, two seeds per model, at equal gain. All checks pass; by the rule, twofold protection is refuted for each size | `run_p4_equal_gain.py` with `p4_equal_gain_span_size_*.yaml`, `analyze_p4_equal_gain_followups.py e8`; reading rule in `docs/reading-rules_2026-12-30_e8.md` | b61d7be |
| `p4_stopped_stream` | Edits stopped on validation data and carried through Suite C1 | `run_p4_stopped_stream.py` with `p4_stopped_stream_*.yaml` | 0afb0d0 |
| `p4_router_anchors` | Experiment E9: the stored modules of `p4_stopped_stream` read again without training, behind the router with its anchors on the base skills, behind it without them, and with each module held open, both models, eight splits, three edits. All checks pass; by the rule, it is refuted that the router without anchors at least halves the change. The "+" is an uncommitted change to a diagnostic script that this run does not use | `run_p4_router_anchors.py` with `p4_stopped_stream_*.yaml`, `--analyze`; reading rule in `docs/reading-rules_2026-12-30_e9.md` | 22e70bd+ |
| `p4_plasticity_diag` | Single-seed diagnostic on Gemma-3-1B | `run_p4_plasticity_diag.py` | not stored |
| `manuscript_figures` | Figures of the manuscript | `replot_merged_figures.py` | |

## Folders of the ingredient factorial and the archive

| Folder | Contents |
|---|---|
| `outputs/paper1/factorial_ufr_tuning` | NEAT tuning run of the factorial pre-registration (Amendment 2), run by hand before `p1x_factorial_ufr` |
| `outputs/paper1/factorial_ufr_pilot` | Fit-only pilot of the factorial pre-registration (Amendment 1), run by hand; verdict "not comparable" |
| `outputs/_archive/` | Superseded pilot outputs kept for the record (`factorial_ufr_pilot_amendment1_hero_ops`) |

`run_selector_ablated_ufr.py --reaggregate` rewrote `outputs/paper1/selector_ablated_ufr/summary.json` on 2026-12-14 with the float32 sensitivity cap; the version before it is `summary.pre_reaggregate.json`.

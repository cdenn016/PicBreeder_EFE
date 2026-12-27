# Audit items left open on 25 December 2026: outcome

One line per finding, by area. All runs named here are still to be started. A review on 27 December found eight further defects in these changes; all eight are repaired, among them P2SUB1-03, whose first repair could loop without end. The Suite B scripts of Paper 3 now read `suite_a.paraphrase_items`, and the 10-seed presets of phases 3b, 5b and 6 score the cross-family audit against held-out null passages.

## Area p1

## Area p1: remaining findings

Interpreter runs used 2 threads. The selected tests/ files gave 926 passed, 14 skipped, 1 failed; the failure was a test
that pinned the old frontier-pool behavior under the never-used key, it was updated, and that file plus
tests/test_audit_remaining_p1.py then gave 28 passed. No GPU check, no real process pool, no long run.
Commands below run from the tree with PYTHONPATH as in the brief and interpreter C:/anaconda/python.exe.

### Earlier audits
- P1CORE-30: fixed. Cholesky factor and eigenvalues were already cached; the scale quantiles now are too (same bits). solve_triangular was not substituted (changes bits).
- PERF-02: fixed. CLIPSemanticScorer takes FP16 where BF16 is only emulated and moves the text tower off the GPU. CUDA only, untested here.
- P1ENG-01: fixed (already in the tree: copy flags and barred count are saved and restored; elapsed wall time is still not).
- P1ENG-22: fixed-behind-option. branching.archived_parents_tie (off): archived parents tie with the top winner, tie drawn one-parent.
- P1DIAG-23: fixed-behind-option. DifferentiableCPPN / train_sgd_twin(depth_blocks=True), off by default.
- PERF-15: fixed-behind-option. diagnostics.incremental_koleo (off), used by all three runners.
- P1SEVO-02: fixed (already in the tree: --eval-only loads the finished injection arm; stage2_controls is in the combined summary).
- P1SUFR-02: fixed. The measure cache already checked its inputs; the re-rendered archive cache now checks the winner-genome hash too.
- P1SUFR-33: fixed-behind-option. run_cyclic_forgetting.py --no-clip (--group human_bred only) loads no CLIP.
- GAP-3-3: fixed. The DINOv2-space values are produced (uniform_archive_dinov2_*, recompute_text_numbers_2026_12_22.py) and run_ablations now marks native-archive comparisons with the pixel arm cross_space. The manuscript number was not checked (outside the tree).
- TESTQA-02: not-done (its test is llm_efe_picbreeder/tests/test_track2b_dsl.py, not in this area).
- P1DIAG-13: fixed. run_semantic_emergence.py prints and pools the active-sweep values beside the all-sweep ones; they enter no test.
- P1DIAG-14: fixed. num_valid_axes is reported; the ratio itself is unchanged.
- P1-S-UFR-1: fixed-behind-option (already in the tree: blocks without unlearned edits in the selector, positive-control and factorial analyses; lr 1e-4 rerun configs). Main tables and the 3e-3 default stay.
- P1INFRA-02: fixed (already in the tree: the 10-seed configs set suite_a_output_dir and Suite A reads it).
- P1DIAG-03: fixed. All six callers go through matched_num_conns, which warns when the count is raised; same numbers.
- P1CORE-20: fixed-behind-option (tie_inherits_both false; the barred one-parent 10-seed run exists). baseline_random.yaml and uniform_random_dinov2.yaml keep the stored rule; the selector uniform arm now has --uniform-one-parent.
- P1CORE-21: needs-run (python scripts/run_efe_offspring.py --single-view-noise --output-dir outputs/paper1/efe_offspring_10seed_single_view_noise, about 0.6 h at the stored 98 s per run).
- P1ENG-02: fixed-behind-option. Under branching.reject_frontier_copies a better copy now replaces its twin; new config configs/reruns/semantic_branching_efe_corrected.yaml (not run). No image-similarity check was added.
- P1-EVAL-1: fixed-behind-option. The HSV rerun exists (outputs/paper1/selection_growth_factorial_hsv). The one sentence saying that the first run departed from the design is in docs/, not this area.
- ARCH-01: fixed. Both clone_model methods in layerize.py copy every buffer. (The LayerizedDAG half is not in this area.)
- ARCH-14: fixed. score_names_forced_choice.py states that its percentile interval undercovers with few runs.

### Latest audit
- p1-scripts-ufr#6: fixed-behind-option. run_selector_ablated_ufr.py --twin-workers N (at most 8 single-thread processes), recorded in the settings when above 1. Tested with a serial stand-in only; the positive-control script has no such flag.
- p1-scripts-ufr#9: needs-run (python scripts/analyze_twin_fit.py --root "<main checkout>" --output-dir outputs/paper1/twin_fit, about 0.1 h, estimate).
- performance#8: fixed-behind-option. --depth-blocked-sparse-twins (selector) and depth_blocks=True; masked forgetting in ufr_tests and factorial_ufr still use the dense pass.
- performance#11: fixed-behind-option. run_cyclic_forgetting.py --rectangle-loss opens the shortcut to the four stored groups. The one-round probes need the full picture for their per-step held-out trace, so that half is no defect.
- gap-paper1-forgetting-pilot#4: fixed. The twins step has since run (picbreeder_positive_control_lr1e-4, 25 December) and the analysis with forgetting_where_learned was written; nothing left to decide. I did not read its numbers.
- gap-rerun-coverage-and-engine-mixture#7: needs-run (python scripts/run_selector_ablated_ufr.py --config configs/reruns/selector_ablated_ufr_lr1e-4_one_parent.yaml, after copying runs/ without uniform_random_*; about 18 h, the finding's figure). The config and the matched arm are new.

### For the user
- Whether to run the 18 h selector audit and the 0.6 h offspring run.
- reject_frontier_copies changed meaning (better copy replaces); no shipped config or stored run had set it.
- tests/test_paper1_equal_score_crossover.py now expects diagnostics keys to stay out of the phase 10 fingerprint.

## Area p2

## Area p2 report

Tests run (CPU, 2 threads): tests/test_audit_remaining_p2.py (11 passed); the Paper 2 test files in two batches
(308 passed, 3 skipped, 1 failed and then fixed; 179 passed). The batch with the one failure was not rerun whole: the
fixed test was rerun in the second batch. P3/P4 test files and the root tests/ were not run. No real model was loaded.

"10-seed" below = the never-run *_10seed.yaml presets of phases 2, 3, 3b, 5b, 6, 7, which now carry the corrected keys
(marked "# corrected"). Stored, l8 and 5-seed configs are unchanged.

### P2 ids
- P2CORE-01: not-a-defect (already fixed in live code: buffers are inspected)
- P2CORE-02: fixed-behind-option (evolution.burst_elite_once; set in phase6 10-seed)
- P2CORE-27: fixed (curation reuses the activations of encode_batch; second SAE pass removed)
- P2CORE-06: fixed-behind-option (rescore_frontier_from_mean: false, now also in the 10-seed presets)
- P2CORE-19: fixed-behind-option (audit.gate_novel_maps_without_pass_through, share also reported; new config tier1_gemma3_1b_track1_corrected.yaml with center_symmetry_even_part)
- P2SUB1-03: fixed (macro source parent by macro_id, pruning to a fixed point; macros unused, so no number changes; no new test)
- P2SUB1-06: fixed (prefix tensor on the model device; CUDA path not executed)
- P2SUB1-28: fixed-behind-option (docstring names the target directions; teacher.input_basis: residual_pca, or --ablate residual_pca_inputs)
- P2SUB1-04: fixed-behind-option (legacy_operators: false in the 10-seed presets)
- P2SUB1-05: fixed-behind-option (audit.words_from_text in phase3 10-seed)
- P2SUB2-19: fixed-behind-option (exec_validity.check_rendered_trace; set in phase6 10-seed)
- P2SUB2-03: fixed (prep file records the curation and whitening settings and they are compared; the stored file without them is still accepted; 10-seed and l8 still share the 5-seed prep path)
- P2SUB2-01: fixed-behind-option (phase6 10-seed now has the full-input settings)
- P2SLATE-04: fixed-behind-option (device placement and list EOS fixed directly; mutator.unified_sentence_stop for the base stopping rule; docstring corrected; cache_position not passed; mutator moved to llm_mutator.py)
- P2SLATE-05: fixed-behind-option (retry_own_request: true, now in phase5b 10-seed)
- P2SLATE-10: fixed-behind-option (audit.gate_rules.incompat_uses_outside_mask; phase7 10-seed)
- P2SLATE-19: fixed-behind-option (phase5_validation.continual_edit_cold_start; report names the start; phase3b 10-seed)
- P2SLATE-20: fixed-behind-option (audit.gate_rules.prop6_counts: false drops the gate; note added to Panel F. Switching to gradient support, as the audit proposed, is wrong: it is identical for Adam and SGD)
- P2SEARLY-17: fixed (SELECTION_NULL_REPORT now states what D1 and D2 keep; arms unchanged)
- P2SEARLY-18: fixed-behind-option (audit.common_archive in phase3 10-seed; withdrawing the 4.24x claim and Gate 1a is a manuscript edit, not done here)
- P2-ENG-1: fixed-behind-option (rebase_unimproved_bursts: false in 3b, 5b, 6 10-seed, including the 3b language-model arm)
- P2-T2A-2: fixed-behind-option (legacy_operators: false in 10-seed)
- P2-T2A-3: fixed-behind-option (same key)
- P2-T2B-2: fixed-behind-option (crossover_keeps_fitter_inputs and guard_operands in phase6 10-seed)
- P2-T3-1: fixed-behind-option (edit_learned_r2_min, xor_edit_on_learned_channels in phase7 10-seed)

### PERF, ARCH, TESTQA
- PERF-05: fixed-behind-option (observers.llm_judge_project_last_position already existed; set in phase2 10-seed; no further restriction to label rows)
- PERF-09: fixed (packed pooling, only the used KV layers cloned; checked equal on tiny models; per-row tokenization and copies unchanged)
- PERF-10: fixed (run_sae=False on likelihood passes; the lazy second view and the dark-matter skip would change batches or recorded fields and were left)
- PERF-13: fixed-behind-option (mutator.unified_batch in phase 3b; samples differ, off everywhere)
- PERF-18: fixed (edge weights unbound once per pass, values and gradients bit-identical; one matmul per depth not done because it changes rounding)
- PERF-20: fixed (projection of identical candidates reused between selection and update; the k-NN double whitening and the CUDA CPU pinning are unchanged)
- TESTQA-02: not-a-defect (already fixed: functional checks and timing are separate tests)
- ARCH-14: not-done (the only remainder, the percentile-interval note, is in scripts/score_names_forced_choice.py, outside this area)
- PERF-12 (and PERF-15): not-done (their code is in grafting/, plasticity/, run_p3*/p4* or src/efe_picbreeder, outside this area)

### New findings
- p2-core#2: needs-run (python llm_efe_picbreeder/scripts/measure_rotary_rounding.py, about 0.1 h). New option teacher.float32_buffers keeps the rotary frequencies in float32 for Paper 2 runs; set nowhere.
- p2-scripts-a#4: fixed-behind-option (audit.null_match_active_nodes in phase3 10-seed; a corrected null for the stored 5 seeds is about 0.75 h in a new config)
- performance#13: fixed-behind-option (teacher.length_group_size; set nowhere)
- p2-scripts-b#7: fixed-behind-option (continual_edit_cold_start; rerun of the audit about 0.3 h)
- p2-substrates#3: needs-run (python llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py --config llm_efe_picbreeder/configs/phase7_shared_bridge.yaml --ablate X, X in curriculum, floor_term, split_halves, sampled_parents, connection_cost, residual_pca_inputs; about 1 h in all on 5 seeds, about 2 h on 10 once phase3b 10-seed exists)
- tests-deadcode-types#8: fixed (deleted compute_zlib_ratio, ContinualEditBenchmarkReport, curves_from_sweep_points, RandomMadLibsNullGenerator.sample_batch; no callers. compute_subspace_orth_leak (run_p3), set_encoder_factory and mean_over_included (src/) belong to other areas; test-only functions kept)

### For the user to decide
1. The 10-seed presets are now corrected campaigns, not replications of the 5-seed design (tests updated to say so). Reverting is deleting the "# corrected" lines.
2. Whether the 10-seed runs should also set teacher.float32_buffers.
3. Whether to run the Track 3 ablations.
4. The manuscript claim 4.24x / Gate 1a (P2SEARLY-18).

## Area p3

## Area p3: remaining findings

Corrected settings are named in two new, never-run configs, llm_efe_picbreeder/configs/p3_{gemma2_2b,gemma3_1b}_corrected.yaml (ten seeds, own folders). The registered and ten-seed configs are unchanged. Keys are listed in docs/p3-protocol-differences.md (last table).

- P3LIB-01: not-done (only the index and device mismatches in p3_suite_b_protocol.py are fixed; the CPU tensors of p3_suite_a_protocol.py stay: no script or config can select CUDA and there is no CUDA device to test on)
- P3LIB-02: fixed (cache_prefix takes fp32_head, head cache checks the device, autocast off on the float32 head; the LayerNorm fallback to the model-dtype norm is unchanged)
- P3LIB-19: fixed-behind-option (suite_a.ppl_pooling, p_nat_unit, collapse_nll_scope)
- P3LIB-27: fixed (unused base_probs no longer cached; base and evaluation model are still both resident)
- P3-SUITEB-LIB-2: fixed-behind-option (suite_a.paraphrase_items: same_as_test_std; the two-view EoT still splits different items)
- P3-SUITEA-1: fixed-behind-option (suite_a.h1_collapse_rule; the unedited model's rate is now printed under either rule)
- P3-SUITEA-2: fixed-behind-option (suite_a.h1_fluency_source: off_topic; baseline selection on val keeps the target-token gate)
- P3-SB-G2-2: fixed (already in the live code: retained lift is printed and ratios below half are marked, B2 prints the T0 lift start and end)
- P3LIB-15: fixed (already in the live code: constant-answer floor in both Suite B reports)
- P3LIB-16: fixed-behind-option (suite_b2.h5_acc_basis: gain_above_unedited)
- P3LIB-03: fixed (num_trainable_parameters override, coords moved to the weights' device)
- P3LIB-18: fixed (zero-leakage report now counts independent test items and shared Suite A continuations; no B1_incompat val split was added, nothing selects on Suite B1)
- P3LIB-17: fixed-behind-option (suite_a.h3_win_needs_positive_para_lift; templates still mix singular and plural, which needs new continuations)
- P3LIB-21: fixed-behind-option (suite_a.steering_fit_tokens: content, now named in the corrected configs)
- P3SCR-02: fixed-behind-option (suite_b2.val_fp32_head, now named in the corrected Gemma-3 config)
- P3SCR-05: fixed-behind-option (suite_b2.static_t0_mean_vector and static_applied_vector, now named in the corrected Gemma-2 config; the CAST gate quantile stays 0.92 vs 0.95, printed in both reports)
- P3SCR-09: fixed-behind-option (suite_b2.shared_audit_rules plus external_ppl_bos; audit prompt choice still differs, and there is no single shared function)
- ARCH-19: not-done (merging two 5,000 to 6,000 line scripts with the listed behavior drifts would change numbers of one of them unless every drift became a switch, and identity cannot be checked without both Gemma models)
- PERF-06: fixed-behind-option (suite_b1.reuse_unchanged_rows, Gemma-3 Suite B1 only, off everywhere; not in B2, the integrity probe or the Paper 4 diagnostic)
- PERF-07: fixed (live-tail evaluation reuses the cached base log-probabilities and one graft log_softmax, bit-identical; candidates are not batched, which would change float sums)
- PERF-08: not-done (the Suite A part is one 16-column whitening per dense-MLP step, negligible beside the tail pass; the other parts are Paper 4 files)
- PERF-11: not-done (fusing the two tail passes of Gemma-2 training changes the padding and float32/BF16 sums; the saving was never measured and no long run is pending)
- PERF-12: fixed (Suite A and both Suite B audits keep each external model across seeds; the duplicate NLL pass is removed; residuals and NLL are still two passes)
- p3-scripts#4: not-done (a float32 B2 path needs a second model, copying of the attached LoRA weights at every evaluation and new runs of all arms; ratios below the rounding floor are already withheld; author's decision)
- p3-scripts#11: fixed-behind-option (same switch as PERF-06)
- performance#5: not-done (the previous round removed the repeated KL in the guard; getting from the remaining softmaxes to two needs a separate curve evaluation beside the guarded one)
- gap-manuscript-numbers-without-producer#6: fixed (the finished v6 run in outputs/paper3/p3_suite_b_gemma2_2b_v6 stores and reports all five float32 seeds together, 2.07x as printed; I did not compare the whole table with the manuscript; the old report is read-only and unmarked)

### Runs (nothing was started)

Order per model: Suite A, then Suite B. Estimated from the stored five-seed wall times, doubled: Gemma-3 about 11 h + 19 h, Gemma-2 about 14 h + 27 h, about 70 h in all.

    python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma3.py --config llm_efe_picbreeder/configs/p3_gemma3_1b_corrected.yaml --resume
    python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py --config llm_efe_picbreeder/configs/p3_gemma3_1b_corrected.yaml --resume
    python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma2.py --config llm_efe_picbreeder/configs/p3_gemma2_2b_corrected.yaml --resume
    python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py --config llm_efe_picbreeder/configs/p3_gemma2_2b_corrected.yaml --resume

## Area p4

## Area p4 (Paper 4)

All new keys are absent from every existing config, so stored runs are unchanged. No config was edited: a test requires the 10-seed presets to equal the registered ones. No long run was started.

- P4-LIB-2: fixed-behind-option (`suite_cX.wise_routing_loss`; the deployed-gate runs have now run and log WISE own-token recall 0.74/0.62 on Gemma-3 C1/C2 and 0.95/0.91 on Gemma-2; side memory from pretrained weights is not implemented: this side FFN reads centered unit residuals and has no gate branch, so the layer's MLP weights do not map onto it)
- P4LIB-03: not-done (CUDA-only; no GPU here and no CLI path passes a device to the runner, so a port of module, index and SAE placement could not be tested; CPU runs are not affected)
- P4LIB-04: fixed-behind-option (`evaluation.fallback_final_norm: float32`; the autocast guard is added directly)
- P4LIB-05: fixed (Integrity-32 and its base now use the float32 head under --force-consensus-evals and --verify-consensus-seed)
- P4LIB-06: fixed-behind-option (`routing.grace_loose_rule: off_topic`)
- P4LIB-07: fixed-behind-option (`routing.key_scale_floor: off_std`, `routing.off_hi_quantile`)
- P4LIB-14: not-done (conflicting pairs on the same entities need new hand-written task content, the author's benchmark; done: `experiment.answer_openings: prompt` moves fixed openings into the prompts, and the leakage report lists test continuations shared across tasks)
- P4LIB-15: fixed-behind-option (`routing.train_gate: deployed`; both deployed-gate runs exist)
- P4LIB-16: fixed-behind-option (`suite_c2.anchored_sae_ablation`, `routing.union_bound_on_anchors`, `routing.grace_gate_center`)
- P4LIB-17: needs-run (blind audit now also reports edited and T0 prompts apart; `run_p4_all_gemma3.py --suite aggregate --overwrite --summary-dir <new folder>` and the gemma2 script, with `--config` for the deployed-gate configs; about 0.05 to 0.1 h per run folder. This rewrites the blind-audit JSON in runs/ with the same registered numbers plus the new keys, so work on a copy if the file must stay byte-identical)
- P4LIB-18: fixed (new field `deployed_params` in arm summaries of new runs, `active_params` unchanged and defined in the report)
- P4LIB-26: fixed (the pass stops after the highest requested layer; bit-identical on the tiny model)
- P4SCR-01: fixed-behind-option (`--corrected`, from the earlier round)
- P4SCR-02: fixed-behind-option (`--corrected` now takes base logits through the guard and repeats every pass)
- P4SCR-03: fixed-behind-option (`--corrected`: an arm without both audits, or with collapse under either, fails the gate)
- P4SCR-05: fixed (correlations now also printed for C1 with C3; C1, C2, C3 apart were already there)
- P4SCR-18: fixed (new fields proj_norm_deficit, sin_psi, sin2_psi; report text and table say deficit and sin; old field names kept for the stored summary)
- PERF-01: fixed (the fallback uses the cached float32 head, bit-identical; the second pass is covered by `evaluation.repeat_every`)
- PERF-12: fixed (Paper 4 auditors and their probes are loaded once per suite; the Paper 3 and diagnostic call sites are not mine or superseded)
- PERF-19: fixed (loops over tasks that have tokens; the norm-matched graft routes once)
- PERF-26: fixed-behind-option (`routing.whitening: low_rank`)
- p4-rest#4: fixed-behind-option (`routing.key_scale_floor: off_std`)
- p4-rest#7: fixed-behind-option (`evaluation.repeat_every: n`)
- statistics#17: fixed-behind-option (`stats.majority_rule: four_fifths`; the author's decision whether to use it)
- gap-equal-gain-estimators#3: not-done (one common function for Papers 2 to 4 needs other areas' files; the Paper 4 readers moved unchanged into plasticity/equal_gain_reading.py, importable by the others)
- performance#1: fixed-behind-option (`suite_c1/c2.gen_batch_arms`; identical texts on the tiny model, not checked on Gemma)
- performance#2: fixed-behind-option (`evaluation.skip_unedited_rows`; agrees to 1e-5 on the tiny model, not checked on Gemma)

Tests: llm_efe_picbreeder/tests/test_p4_remaining_options.py (16 passed). The test_p4_*, stage2_p4 and audit_p3_p4/p4 files gave 266 passed and 2 failed; both failures were fixed and those two tests rerun and passed. Six other plasticity-touching test files: 48 passed.

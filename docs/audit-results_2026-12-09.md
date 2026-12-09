# EFE_Picbreeder codebase audit, 2026-12-09

Nine read-only investigator agents swept disjoint scopes of the repository. Findings are reported as the investigators returned them, condensed. Each entry states whether its evidence was executed or obtained by reading. No adjudication (skeptic/defender) pass has been run, so every entry is an investigator claim unless marked "spot-checked". The experiment scripts and the pytest suite were not run.

Sections A through I are one per investigator, in the order they returned. The summary, the spot-checks and the coverage gaps are in the final section.

## A. LLM phase scripts and config wiring (`llm_efe_picbreeder/scripts/run_phase*.py`, non-p4 YAMLs)

Not covered in this section: `run_wave_c_p2_p3_reverify.py` and the `p3_*`/`p4_*` configs. The investigator tabulated the shipped `outputs/*/runs/*.json` checkpoints and found them consistent with the shipped YAMLs (generations and eval counts match per arm in phases 2, 3, 3b, 5b, 6), so the resume and cache findings below are latent defects and not evidence that shipped numbers are contaminated.

### A1. Phase 3 report and verdict embed frozen results; `GO` is unreachable (HIGH, read-only)

`run_phase3_sae_eot_ablation.py:2377-2474, 2482-2508, 2637, 2716-2749`. `render_phase3_markdown_report` writes literal measured values into the gate table beside live ratios (`:2716` `41.6 ± 6.6` vs `8.4 ± 1.5`; `:2722` `+0.552 ± 0.036` vs `+0.370 ± 0.091`, `1.49x`, `5/5`). Three verdict cells are literals regardless of the computed gates (`:2719`, `:2725` with `p_two=0.6875`, `:2737` `16/16 (100.0%) FAIL`). `build_h2_verdict_summary` joins `SEED42_BLIND_AUDIT_FINDINGS` to the current run's elites by rank only (`:2482, 2496-2497`); the table has 16 entries, all `FAIL`. A rerun with a different config, seed list or `audit.blind_audit_seed` inherits the old hand labels for whatever text now sits at rank N, `blind_gate_pass` (`:2508`) is always False once 16 elites exist, and `overall_go` (`:2517-2525`) can never be True. The `0.15` at `:2508`, `threshold_pct: 15.0` and `"seed": 42` are literals; YAML `audit.h2_max_exploit_deepity_rate` is never read. Weaker instances: `run_phase6_track2b_dsl.py:1961-1968` and `run_phase2_observer_ablation.py:2085-2100` (literal win counts and p-values beside live means).

Fix: render every number and verdict from `regime_summaries`/`paired_vs_full`/`gates`; load the blind audit from a JSON keyed by seed and realized text, marking unmatched elites `UNAUDITED`.

### A2. Resume reuses checkpoints on file existence alone; default-on in phases 3, 3b, 5b (HIGH, read-only)

`run_phase3_sae_eot_ablation.py:2774, 2857, 2938`; `run_phase3b_deepity_cure.py:2326, 2389, 2536, 2690`; `run_phase5b_tier2_and_horizon.py:3000, 3075-3088, 3202, 3239`; `run_phase6_track2b_dsl.py:2102, 2385`; `run_phase7_shared_bridge.py:1231`; `run_phase2_observer_ablation.py:2223-2228`. Phases 3, 3b and 5b declare `--resume` as `store_true, default=True`, so the flag is a no-op and resume is on unless `--no-resume` is passed. The skip condition is `cp.exists()`. A smoke run with `--outer-gens 5` writes `runs/{regime}_seed{s}.json` into the default output directory, and the next plain invocation aggregates the 5-generation runs as the 150-generation experiment. The same holds for any YAML edit in 3b/5b/6/7. Phase 3b also reuses `phase5_audits.json` and phase 6 reuses `cross_family_audit.json` when runs were re-executed in the same invocation. Phase 2 has a guard, but it checks only `regime`, `seed`, `outer_gens`, `outer_pop`.

Fix: store a hash of the resolved config section plus CLI overrides in each checkpoint and treat a mismatch as pending; make resume opt-in.

### A3. Phase 3 `evolution.lambda_epi` and `evolution.lambda_prag` are never read (HIGH, executed key diff plus read)

`run_phase3_sae_eot_ablation.py:1733-1744, 1755-1756`. Every regime branch assigns literals which go straight into `Track2CascadingConfig`. Editing either YAML value changes no arm. `n_views` is likewise literal.

### A4. Derived caches are not keyed on the config that produced them (HIGH, read-only)

`run_phase1_track1_ufr.py:1403-1406` (`{teacher_key}_corpus_dataset.pt` returned if it exists; corpus and teacher parameters consulted only on a miss). `run_phase3_sae_eot_ablation.py:342-345` (`naive_zscore_moments.pt`, path fixed by YAML and shared across every `--out-dir`). `run_phase5b_tier2_and_horizon.py:1571-1600` (`gemma2_2b_shared_prep.pt` accepted if both bank keys are present). `shared_concept_router.py:281-284` via `run_phase7_shared_bridge.py:1198` (bridge cache embeds encodings of phase 3b evolved texts while `build_seed_bridge_dataset` re-reads the run JSON live at `:442`, so regenerating phase 3b leaves the cache describing old texts). Phases 2, 3, 3b, 5b-A and 6 load the phase 0 artifact without comparing its stored `model_id`/`hook_layer` to the YAML `teacher` block.

Fix: save the generating parameters in each cache and rebuild or raise on mismatch.

### A5. Phase 5b: after a partial run, ISTA and cross-family audits are silently skipped for the other experiment (HIGH, read-only)

`run_phase5b_tier2_and_horizon.py:3087-3088, 3139-3141, 3303-3305, 3493-3496`. `--only-exp-a` writes `ista_audits.json` and `cross_family_audits.json`; a following `--only-exp-b` or full run finds both files, sets `need_ista` and `need_cf` False, and builds the report with no Exp B audits and no error. The per-arm clause `any(a not in ista_audits for a in EXP_B_ARMS)` is AND-ed with `need_ista` and is dead. Extending `--seeds` leaves stale audits by the same mechanism.

### A6. Phase 6: direct-goal target depends on a seed's position in `--seeds`; pairing depends on `--arms` order (MEDIUM, read plus executed inspection)

`run_phase6_track2b_dsl.py:2094-2098, 2100, 2114-2116, 2362-2365`. `paired_target_idx = burst_records[s_idx % len(...)]` uses the enumerate index, so `--seeds 256` alone selects a different target than seed 256 in the full sweep. `paired_matched_gens`, `paired_target_idx` and `paired_mean_nodes` update only when `cascading_ast_stitch` is processed earlier in the same loop; an `--arms` order with cascading last or absent runs flat and direct at YAML `flat_matched_gens: 68` with a keyword-fallback target even when the cascading checkpoint is on disk.

### A7. Phase 5b: YAML knobs shadowed by literals; summary records the YAML value (MEDIUM, read plus executed key diff)

`run_phase5b_tier2_and_horizon.py:3062, 3107, 3153, 3161, 3313, 3321, 3329, 3598, 122-123, 1872`. `mutator.use_prefix_kv_cache` is never read. `experiment.cpu_bf16` is never applied (literal `cpu_bf16=True`, `dtype=torch.bfloat16`), yet `summary.json` records the YAML value, so setting it false yields a summary stating a dtype the run did not use. `exp_a_horizon.arms` and `exp_b_tier2.arms` are never read. Cross-family scoring uses literal `tau=15.0` (`:1872`). Never read: `matryoshka_sae.d_sae`, `apply_b_dec_to_input`, `target_l0`, the `jumprelu_sae` equivalents, `exp_a_horizon.teacher.center_input_mean`.

### A8. `.get()` fallbacks differ from the YAML values (MEDIUM, read-only; all current keys are present and spelled correctly)

`run_phase7_shared_bridge.py:191-218, 260` (thirteen keys, for example `num_generations` 320 vs 380, `lambda_conn` 0.0045 vs 0.0015, `boltzmann_beta` 3.0 vs 5.0); `run_phase1_track1_ufr.py:138-157` (`twin_steps` 2500 vs 2000, `twin_lr` 8e-3 vs 0.015); `run_phase3b_deepity_cure.py:1402` (`continual_edit_lora_lr` 2e-3 vs 5e-4). A misspelled key silently changes the experiment. Fix: index required keys with `[]` or validate the key set at load.

### A9. Phase 1 ignores `experiment.output_dir`, and all modes write the same summary files (MEDIUM, read-only)

`run_phase1_track1_ufr.py:85, 1502, 1661-1663`. `summary.json`, `summary.csv` and `PHASE1_TRACK1_REPORT.md` carry no mode in their names, so a dry-run or single-teacher mode without `--output-dir` overwrites the five-seed summary and report. There are no per-seed checkpoints to rebuild from.

### A10. Blind-audit file and gate thresholds bypass the config (MEDIUM, read-only)

`run_phase3b_deepity_cure.py:2757-2762, 2143, 2266, 1874`; `run_phase5b_tier2_and_horizon.py:3549-3554`. Both auto-load `runs/blind_audit_seed42.json` whenever it exists; its contents are per-arm aggregate rates not tied to elite text, so the old hand audit feeds `evaluate_verdicts` after any rerun. The deepity gate is the literal `15.0`; YAML `audit.h2_max_deepity_rate_pct` is never read.

### A11. Diagnostics constants shadow YAML `audit.*` keys in phases 3, 3b, 5b (MEDIUM, values currently coincide)

`run_phase3_sae_eot_ablation.py:1510-1512, 1526, 1096-1098`; `run_phase3b_deepity_cure.py:1013-1015, 1031, 1272, 1567`; `run_phase5b_tier2_and_horizon.py:1338-1340, 1356`. `audit.revisit_lag`, `revisit_cos_threshold`, `semantic_cos_threshold`, `v_audit_views` are present in all three YAMLs and read by none. Phase 3b's audits call `score_calibrated(..., tau=15.0)` instead of `teacher.tau`.

### A12. Suspicion: phase 3b `madlibs_loose_ref` vs `madlibs_tight_nll` differ in three coupled factors (MEDIUM)

`run_phase3b_deepity_cure.py:2542-2545, 2612-2615`. `use_loose` switches the naturalness band, the concept bank (raw vs scrubbed) and the lexicon/realizer together, so a difference between the arms cannot be attributed to the NLL band alone.

### A13. Suspicion: phase 3 regimes labelled "strictly orthogonal 1-factor ablations" change several factors (MEDIUM)

`run_phase3_sae_eot_ablation.py:1732-1744, 1815-1816`. `pure_epistemic` also turns off the tail gate, branching and `alpha_nat`; `fixed_single_concept` also turns off branching. `no_bald_pragmatic_only` and `no_eot_single_view` are single-factor.

### A14. Remaining YAML keys with no reader (LOW)

Phase 1: `experiment.name`, `experiment.output_dir`, `corpus.coord_dim`. Phase 2: `teacher.tier_name`, `teacher.center_input_mean`, `teacher.eot_views`, `substrate.kind`, `substrate.lexicon_screen_disjoint`, `evolution.mode`. Phase 3 and 3b: `teacher.center_input_mean`, `teacher.apply_b_dec_to_input`. Phase 6: `audits.v_audit`; the random null uses literal `num_views=2` (`:2159`).

### A15. Reachable crashes on optional CLI paths (LOW)

`run_phase0_sanity.py:1336, 1353`: `--out-dir` outside the repo makes `relative_to(REPO_ROOT)` raise after all tiers have run and before `summary.json` is written; phases 3, 3b, 5b hit the same at summary time. `run_phase3_sae_eot_ablation.py:1730`: `--seeds N` outside `fixed_single_concept_targets` raises `KeyError`. `run_phase7_shared_bridge.py:1216` passes the YAML seeds to the extractor under a `--seeds` override.

### A16. Phase 1 algo companion ignores the `evolution:` block (LOW)

`run_phase1_track1_ufr.py:1632-1643, 1647`. `algo_evo` is built from literals; only four keys come from YAML.

### Checked and clean

Seed propagation in the phase scripts (local generators throughout; no global-RNG consumer found in `src/llm_efe_picbreeder` outside `grafting/` and `plasticity/`). Per-(arm, seed) output filenames do not collide within a phase. The phase 5b SAE swap `enc_b.sae = ...` is sufficient. In phases 2 and 6 every `Track2CascadingConfig` field present in the YAML reaches the constructor.

## B. Visual diagnostics, explorer app, packaging, root tests

Three small CPU scripts were executed by the investigator; the pytest suite was not run.

### B1. Layerized hidden-symmetry and novel-fraction metrics are contaminated by identity pass-through neurons (HIGH, executed)

`src/efe_picbreeder/diagnostics/layerize.py:1611-1630, 1633-1672, 1695, 1705`; consumed by `semantic_emergence.py:814-823`. `extract_layer_maps_and_pca` drops early-output slots (VE-03) but still iterates `is_novel=False` pass-through copies of inputs and earlier hidden nodes. Test genome: three hidden nodes fed only by `y` and `d` (each with exact $E_{\text{sym}} = 0$) plus one `x -> output` skip connection. The three NEAT hidden nodes score `[0, 0, 0]`, yet `raw_hidden_sym_energy = raw_active_hidden_sym_energy = 1.7143` because the `x` pass-through contributes 4.0 once per layer it crosses. `total_hidden_neurons = 7` against 3 structural nodes, so `novel_map_fraction = 1/7` and not 1/3. The bias is asymmetric across the compared models: only the genome-compiled oracle has true pass-through rows (the reinitialized twin trains them dense, `ReLUCPPN` has none). `audit_genome_kumar_ufr` exports these fields.

Fix: restrict the raw/active/PCA symmetry lists and the `total_hidden` denominator to `struct_masks` for genome-compiled models, or report structural-only variants alongside. Falsified if Kumar's App. F definition counts pass-through slots as hidden units and downstream tables use only `raw_novel_hidden_sym_energy` (which was 0.0 in the test).

### B2. A torn final `metrics.jsonl` line makes every post-resume generation unreadable (HIGH, executed)

`src/efe_picbreeder/diagnostics/logger.py:181-187, 209-212`. After a partial last line with no newline, `truncate_from_gen(3)` reports `removed=0` and does not rewrite; the next append lands on the same physical line, and `load_metrics` breaks at the first malformed line, returning `[0, 1, 2]` forever. The rows are on disk but invisible to `load_metrics()[:generations]` consumers. Fix: rewrite whenever a malformed line was seen or the file does not end in a newline; `continue` past a bad line in `load_metrics`.

### B3. Phylogeny helpers hit `RecursionError` on long lineages (MEDIUM, executed)

`src/efe_picbreeder/diagnostics/gallery.py:312-327, 576-586, 609-623`. `_compute_tree_y_layout` raises at depth 500; `trace_best_phylogenetic_chain` raises at 1200. The 1000- and 2000-generation phase 10 outputs exist, and elites get a fresh `genome_id` per generation (`cppn/neat.py:438-441`), so chains of about one link per generation are the normal case. `_best_chain_to` also stores a full list per node (quadratic memory). Fix: make the three walks iterative.

### B4. Probe 2 `hidden_sym_energy` and `internal_to_output_ratio` count dead nodes as perfectly symmetric (MEDIUM, executed)

`src/efe_picbreeder/diagnostics/ufr_tests.py:403-405, 429`. A constant hidden node scores `0/(0+eps) = 0`. The ratio uses the all-node mean and becomes `hidden_mean / 1e-6` if an output channel is constant. Fix: use `active_mean`; return NaN when the denominator variance is below `active_var_eps`.

### B5. Four tests load real `facebook/dinov2-small` with no `slow`/`network` marker (MEDIUM, read-only)

`tests/test_cpu_bf16.py:17, 38`; `tests/test_sanity_checks.py:44-46` (fixture used at `:145`, `:186`). The markers declared in `pyproject.toml:41-44` are used nowhere in the root suite.

### B6. `ufr_tests._mean_std` uses the population SD (MEDIUM, read-only; incomplete VA-06 fix)

`src/efe_picbreeder/diagnostics/ufr_tests.py:114-120`. Feeds every `std_*` field of `RandomDirectionReport` and `hidden_sym_energy_std`, while `layerize._mean_std` and the script helpers use `n - 1`.

### B7. `test_layerized_cppn_hero_checkpoints_exact_equivalence` depends on legacy pickled checkpoints (MEDIUM, read-only plus byte scan)

`tests/test_layerize.py:384, 393`. Raw `torch.load(weights_only=False)` followed by `g.genome_id` on `ckpt["population"]`; `RunLogger.save_checkpoint` now writes plain dicts (`logger.py:162-163`), so the test raises `AttributeError` on any regenerated run and skips on a fresh clone. Fix: load through `safe_load_checkpoint`.

### B8. `llm_efe_picbreeder` imports `datasets` without declaring it (LOW, read-only)

`llm_efe_picbreeder/pyproject.toml:11-19`; imports at `grafting/benchmark_suites.py:789`, `concept_routing_dag.py:821`, `shared_concept_router.py:218`. `plasticity/p4_runner_core.py:37` imports `matplotlib` at module top, satisfied only transitively. The `"efe-picbreeder"` dependency is a bare name with no path.

### B9. `IncrementalArchiveStats.append` generation bookkeeping (LOW, executed)

`src/efe_picbreeder/diagnostics/metrics.py:331-352`. Appending with `gen=None` after a `gen=0` append leaves the new `_gens_buf` slots uninitialized (`torch.empty`) while `_gens_monotonic` stays True. `gen=np.int64(30)` raises `TypeError` because only `isinstance(gen, int)` takes the scalar branch.

### B10. `allow_reuse_address = True` lets a second explorer bind the same port on Windows (LOW, executed)

`src/efe_picbreeder/app/server.py:901`. Two instances bound the same `127.0.0.1` port with no error.

### B11. `median_margin` is the lower median (LOW, executed)

`src/efe_picbreeder/diagnostics/semantic_emergence.py:248`. `torch.median` of `[0.1, 0.2, 0.3, 0.4]` returns 0.2. Fix: `margin.quantile(0.5)`.

### B12. Range-only assertions that cannot fail (LOW, read-only)

`tests/test_ufr_tests.py:77-78, 182-183`; `tests/test_layerize.py:275-279, 362-363`; `tests/test_weight_space.py:183-186`; `tests/test_semantic_emergence.py:269-270`. No test pins `held_out_mse`, `in_mask_adaptation_ratio` or the layer-level symmetry aggregates to a closed-form value, which is why B1 passes the suite.

### Suspicions

Stale hybrid render after a lambda/evolve race (`app/static/index.html:934-950, 952-973`: the debounced lambda POST does not check `hybridBusy`). Non-finite scores would return 400 on every `/api/hybrid/*` call until reset (`server.py:663`, `allow_nan=False`; no path producing non-finite output was found). `HybridSession.step()` commits preferences and RNG state before `observer.update`/`score` (`hybrid_efe.py:506-541`). A second `RunLogger` on one run directory overwrites `lineage.json` (executed; latent because the resuming runner does not record lineage). `sample_layer_column_specs` samples the layer uniformly and then the column (`layerize.py:1059-1063`), oversampling narrow layers and perturbing pass-through rows. `compute_cppn_complexity.activation_hist` counts input and output nodes (`metrics.py:195-198`).

### Checked and clean

`LayerizedCPPN` forward equivalence (max diff 0.0 on a skip-connection genome); `sweep_layer_column` rank-1 path against brute force (1.2e-7); `DifferentiableCPPN` against `CPPNRenderer` (0.0); bilateral flip axis; `metrics.py` core formulas; server index and path validation and cache locking; front-end/back-end field names; root `pyproject.toml` against actual imports.

## C. Visual experiment scripts and root reports (`scripts/`, `configs/`, root `*_REPORT.md`)

Not reviewed in depth: `run_object_ufr_showdown.py`, `run_sanity_checks.py`, `run_phase5_experiments.py`, `analyze_branching_500.py`, `render_gallery.py`, `run_branching_efe.py`. The six ablation configs are consistent with their stated factors.

### C1. Root reports were not regenerated after remediation, and the repo's own post-fix re-run contradicts several headline claims (HIGH, read-only on artifacts and git)

`ABLATION_REPORT.md:35-41, 84-110`; `PHASE12C_CASCADING_REPORT.md:19-23, 31`; `UFR_FORGETTING_REPORT.md:13-21, 32`; `PHASE10_ABLATION_REPORT.md:42`; contradicted by `outputs/wave_c_p1_reverify/WAVE_C_P1_REPORT.md`. Commit `03d568b` changed 13 scripts and 22 `src` files and no root report.

| Claim in root report | Post-fix value in `wave_c_p1_reverify` |
|---|---|
| Baseline A revisit `0.7641`, hidden nodes `5.54` ("stagnation"; RFF-BLR `3.283x` hidden nodes) | revisit `0.0124`, hidden nodes `16.98` against RFF `18.18` |
| RFF-BLR `3.26x` archive-KoLeo advantage over `full_ensemble_replay` | KoLeo `-0.571` (RND) against `-0.594` (RFF); sign reverses |
| Baseline A is "Static ... no online adaptation" | `configs/baseline_a_pixel_surprisal.yaml` sets `pixel_surprisal_static: false` |
| Phase 12C "Clean 5/5-Seed Sweep ... p = 0.0625, all CIs exclude zero" | archive max `u_detail_eot` p=0.1875; top-16 p=0.3125; max broad margin reversed (`0.0461` cascading, `0.0512` flat, p=0.5) |
| Phase 12C breadth `40.6` vs `44.6` niches, p=0.3125 | `40.4` vs `47.8`, p=0.0625, against the treatment |
| UFR forgetting headline for seed 42 at `gen_0199.pt` | `run_ufr_forgetting.py:157-159` now returns `gen_0149.pt` for seed 42 |
| Phase 10 `mean ± std` is `ddof=0`, matching `summary.json` | `run_phase10_ablation.py:1224-1227` writes ddof=1; on-disk artifact is still ddof=0 |

Fix: re-run every regime on current code and regenerate the root reports, or mark each as pre-remediation and superseded.

### C2. The reverify script compares post-fix baselines against a pre-fix RFF-BLR reference (HIGH, read-only)

`scripts/run_wave_c_p1_reverify.py:421, 449-455, 889-890, 898-899`. `stage_ablations` re-runs only `baseline_a_pixel_surprisal` and `full_ensemble_replay`; the "EFE RFF-BLR (Ref)" column is read from pre-fix `outputs/ablations_5seed`. The remediation changed `cppn/neat.py`, `cppn/selection.py` and `observer/rff_blr.py`, all on the RFF path, so the arms differ in code version as well as observer. This also qualifies the right-hand column of the C1 table. Baselines B and C were not re-run.

### C3. The reverify "Post-Fix" sparse-DAG forgetting ratio (`0.581x`) mixes learning rates, code versions and cached pre-fix results (HIGH, read-only on `outputs/wave_c_p1_reverify/kumar/summary.json`)

`scripts/run_wave_c_p1_reverify.py:711-749, 784-794`; `run_kumar_alignment.py:87` (`FORGET_LR = 3e-3`); `run_ufr_forgetting.py:65` (`FORGET_LR = 5e-3`).

| Seed | Source | Forget LR | EFE held-out MSE | SGD held-out MSE |
|---|---|---|---|---|
| 42 | fresh `gen_0149` | 3e-3 | 0.00305 | 0.02728 |
| 137 | cached pre-fix | 5e-3 | 0.00865 | 0.00735 |
| 256 | cached pre-fix | 5e-3 | 0.01472 | 0.01087 |

The ratio of means is driven by seed 42; on the two cached seeds EFE forgets more than the twin. Dense twins for seeds 137 and 256 are reused from pre-fix models with `strict=False` behind a 30 dB gate (`:634`) while `TARGET_PSNR` is 38. The sparse SGD twin for seed 137 is 26.65 dB, below its own gate.

### C4. Incomplete VA-05 fix: `--resume` with a changed config resumes the stale run and stamps the new fingerprint on it (HIGH, read-only)

`scripts/run_phase10_ablation.py:1953, 2003, 2009`; `scripts/run_cascading_exaptation.py:1945, 1952`; `src/efe_picbreeder/engine/branching_archive.py:962-978, 1142-1146`. On a fingerprint mismatch `_is_run_complete` returns False, the runner is built with `resume=bool(args.resume)`, `_try_resume` loads the old checkpoint and overwrites `lambda_epi`, `lambda_prag`, `use_eot`, `tau`, `gamma_amb` from the saved observer, `run()` returns the old summary if the old run already reached `num_gens`, and `_sanitize_run_json_paths(..., config_fingerprint=run_fp)` writes the new fingerprint into it. The cascading flat arm has the same path while the cascading arm is always fresh, so the two arms can come from different configs. `test_va05_...` checks `_is_run_complete` in isolation only.

### C5. A NaN metric yields p = 0.0 in every sign-flip implementation (HIGH if a NaN occurs; none confirmed in current artifacts; executed)

`run_phase10_ablation.py:1154-1171, 1214-1226`; `run_ablations.py:215-246`; `run_cascading_exaptation.py:863-878, 912-917`; `run_wave_c_p1_reverify.py:82-113`; `run_semantic_emergence.py:1301-1310`. With diffs `[0.1, -0.2, nan, 0.3, 0.05]` all three copied implementations returned p = 0.0, because every `>=` against NaN is False. The adjacent means are computed on the finite subset with no reduced `n` reported.

### C6. The Phase 10 "2-view EoT survival / false-positive rate" is the EoT arms' own admission criterion on identical views (MEDIUM-HIGH, read-only)

`run_phase10_ablation.py:631-642, 911, 948, 968`; `encoder/base.py:225` (deterministic `_jitter_offsets`); `PHASE10_ABLATION_REPORT.md:35`. The metric is in-sample for `full_eot_efe` and `control_a` and held-out for `control_b`. On the 5-view test the report's own table shows `98.44%` against `98.11%`, p=0.8125; the "7.06x" headline rests on the in-sample metric at p=0.125.

### C7. Semantic-emergence revisit rate is compared across three embedding spaces at one threshold (MEDIUM-HIGH, read-only)

`run_semantic_emergence.py:706, 763-765, 2206, 2239, 2266`; `engine/runner.py:358-364`; `SEMANTIC_EMERGENCE_REPORT.md:15, 109, 126, 198`. R1 uses DINOv2, R2 the `[DINO, CLIP]/sqrt(2)` concatenation, R3 CLIP only, all at `cos > 0.95`. `winner_dino_embs` and `winner_gens` are collected for every regime and never used for a uniform revisit rate. The R3 collapse is corroborated by the uniform DINOv2 eRank; its magnitude (`0.02%` vs `76.6%`) is not one measurement.

### C8. "95% CI excludes zero" at n=5 is used as evidence where the exact test gives p >= 0.125 (MEDIUM, executed)

`_paired_bootstrap_ci` in `run_ablations.py:261`, `run_phase10_ablation.py:1178`, `run_cascading_exaptation.py:881`, `run_semantic_emergence.py:1317`. For n=5 normal differences under the null, the percentile bootstrap excluded zero in 16.2% of 4,000 trials against a nominal 5%. Any 5/5 same-sign set excludes zero automatically.

### C9. Phase 11 "matched Gen-0 From-Scratch controls" are not budget-matched, share no seed, and are n=1 per concept (MEDIUM, read-only)

`run_exaptation_bursts.py:65, 97-155, 501-510`; `PHASE11_EXAPTATION_REPORT.md:21, 41-42`. Treatment bursts start from elites with 96,000 prior evaluations; controls get the burst budget only (default 3,840). Seeds are 101-106 against 204-205. The report's own table gives the from-scratch skull a larger gain (`+0.0499`) than the stepping-stone mean (`+0.0163`).

### C10. Fingerprint-free result reuse remains in most scripts, and current CLI values are written onto stale results (MEDIUM, read-only)

`run_ablations.py:874-880`; `run_overnight_cpu.py:374-379, 426-428`; `run_exaptation_bursts.py:493-496`; `run_picbreeder_basis_branching.py:1001, 1131`; `run_ufr_forgetting.py:165-167`; `run_kumar_alignment.py:184-187`; `run_semantic_emergence.py:2327, 2666-2681` (`--replot-only` fills `payload["config"]` from current CLI defaults).

### C11. Weight-space headline compares genomes that differ in color mode, generation and source run, at n=1 (MEDIUM, read-only)

`run_weight_space_experiment.py:423-425, 462-463, 500-502, 517-519`; `WEIGHT_SPACE_REPORT.md:10-14`. The hero is HSV at 200 generations; baselines are RGB at 100 generations from the retired 2-seed snapshot. The only matched pair in the script goes the other way on straightness (`0.256` vs `0.321`) and jitter.

### C12. Phase 10 "uniform EoT-verified niches" counted over niche plus frontier-pool genomes; empty sets imputed as 0.0 (MEDIUM-LOW, read-only)

`run_phase10_ablation.py:623-628, 728-738, 900-904, 948, 968`. Whether frontier entries changed any count in current artifacts was not checked.

### C13. Reverify calibration table reports hard-coded constants and a redefined metric as before/after measurements (LOW-MEDIUM, read-only)

`run_wave_c_p1_reverify.py:187-198, 251-263, 281-296, 1064, 1102-1103`. The pre-fix "pinned dead `raw_log_var`" figure is a hard-clamp count, while the post-fix figure is a sigmoid-saturation count that is 0% by construction.

### C14. Smaller confirmed items (LOW)

Unpaired before/after UFR sweep seeds (`run_exaptation_bursts.py:610, 622`; `run_picbreeder_basis_branching.py:1243, 1254`; `run_cascading_exaptation.py:2039, 2048`). Silent `winner = population[0]` fallback when the lineage id is missing (`run_ufr_forgetting.py:131-132`, `run_kumar_alignment.py:153-154`). `fit_high_psnr_sgd_twin` proceeds below target PSNR with only a print (`run_ufr_forgetting.py:208-222`). `total_wall_time_s` covers only the resumed segment (`branching_archive.py:1172, 1458`). `run_overnight_cpu.py:295` resolves `--output-dir` against the working directory, and its docstring advertises checkpoint resume while an interrupted run is deleted and restarted (`:386-395`).

### Suspicions

Cascading's headline metric `u_detail_eot` is the treatment's inner-loop objective, scored with the same critic and views (`run_cascading_exaptation.py:476-487, 1832-1849, 2004-2025`); the "28/28 burst-concept wins" compare concepts chosen because the treatment was applied to them. `run_kumar_alignment.py --reuse-models` likely fails a strict `load_state_dict` on pre-fix cached twins (`:886, 891`). The Phase 12B Gen-300 comparison is one seed per arm against an older-code baseline (`run_picbreeder_basis_branching.py:1055-1073`).

## D. Visual CPPN and engine (`src/efe_picbreeder/cppn/`, `engine/`)

Checks were tiny CPU fuzz scripts; the pytest suite was not run.

### D1. Species sharing gives injected archive parents most of the core breeding pool on branch generations (HIGH, executed)

`src/efe_picbreeder/cppn/neat.py:454-462` with `engine/branching_archive.py:1087-1116`, duplicated at `engine/cascading_exaptation.py:1449-1478`. `_reproduce_with_branching` appends each archived parent with `species_id = -(idx_b+1)` when its stored id is negative or inactive, and `reproduce_population` weights each parent by `1 / sp_sizes[species]` over `breeding_pop`. A singleton pseudo-species gets weight 1.0 while a real winner gets one over its species size. Replicating the pool construction (pop 64, 8 winners, 3 archived parents, 20 seeds), the share of non-elite core offspring whose primary parent is an archived genome was:

| Species in population | `use_species_sharing=True` | `use_species_sharing=False` |
|---|---|---|
| 1 | 0.96 | 0.27 |
| 2 | 0.92 | 0.27 |
| 6 | 0.81 | 0.27 |

Uniform expectation is 3/11 = 0.27. Archived parents also carry `top_score + step`, so they are the fitter side of every crossover. This is on top of the dedicated `branch_offspring` capped at `pop_size // 4`; that the cap expresses an intended archive share near 25% is the investigator's inference. `use_species_sharing` defaults to True and no shipped config overrides it. Archive entries are cloned at insert time before that generation's `speciate`, so they are stored with `species_id=-1` and always take the singleton path.

Fix: compute sharing weights from real population species only and give injected parents the mean winner weight, or pass explicit `parent_weights` from the branching callers. Falsified by a real run whose archived-primary-parent fraction on branch generations is near `n_branch/(n_winners+n_branch)`, or by a statement that near-total replacement every `branch_interval` is intended.

### D2. Frontier pool freezes in the first ~12 generations because it ranks on insertion-time BALD (MEDIUM, read plus existing artifact)

`engine/branching_archive.py:316-322, 384-388`. Admission compares against `bald_score` frozen at insertion, and BALD contracts as the posterior updates. In `outputs/phase10_branching_500/checkpoints/gen_0499.pt` all 64 frontier entries come from generations 0-12 (median 3), with total `branch_uses` = 1. The LLM engine has the same defect (E2). Fix: re-score frontier entries under the current observer before comparing, or rank on a stationary quantity such as a within-generation z-score.

### D3. `boltzmann_select` returns non-finite-score candidates when fewer than M scores are finite (MEDIUM, executed; VC-06/VC-12 fix incomplete)

`cppn/selection.py:87, 111-125, 133-136`. `m = min(num_parents, n)` ignores `n_finite`. Scores `[nan x5, 1.0, 2.0, inf]` with `num_parents=4` returned 2 non-finite parents in 200 of 200 calls, with reported probabilities exactly 0. The VC-06 test covers only `n_finite >= num_parents`. Reachability depends on an observer emitting more than `N - M` non-finite scores.

### D4. Grid cadence perturbs the evolutionary RNG stream in `EvolutionRunner` (LOW-MEDIUM, read-only)

`engine/runner.py:444`. `self.rng.sample(non_winners, sample_k)` runs only on grid generations and draws from the RNG later passed to `reproduce_population`, so `diagnostics.grid_interval` changes the trajectory for a fixed seed. The branching and cascade runners are unaffected.

### D5. `EvolutionRunner` and `CascadingExaptationRunner` checkpoints cannot restore a run (LOW, read-only)

`engine/runner.py:474-486`; `engine/cascading_exaptation.py:1777-1803`. Only `BranchingEvolutionRunner` has a loader. The cascade payload omits `bursted_concepts`, `_last_burst_gen`, `burst_refined_genomes`; `CascadeLineageTracker` has `state_dict` and no `load_state_dict`; `Genome.to_dict` drops the dynamic `_is_elitism_clone` flag that the VE-02 logic reads at `cascading_exaptation.py:478`.

### D6. Burst injection resets the innovation cache mid-generation (LOW, read-only)

`engine/cascading_exaptation.py:1337`. Identical structural mutations in an injected child and a core child get different innovation ids. No invariant breaks; gene alignment and compatibility distance are affected.

### D7. Burst clades do not inherit the outer NEAT/CPPN settings (LOW, read-only)

`engine/exaptation.py:634-678`; `engine/cascading_exaptation.py:1053-1090`. Weight and bias ranges, `compat_*`, init stds and input/output counts are dropped. No shipped YAML overrides these.

### D8. Without dedup, niche buckets fill with genotype-identical elitism clones (LOW, measured on artifact)

`engine/branching_archive.py:282, 310-313`. In `phase10_branching_500/gen_0499.pt`, 53 of 157 niche elites are exact genotype duplicates and 12 niches hold one genotype in every slot. `scripts/run_cascading_exaptation.py` passes the dedup threshold; `BranchingEvolutionRunner` leaves it `None` by default.

### Suspicions

`sample_branch_parents` increments `branch_counts`/`branch_uses`/`total_branches` before the `max_branch_slots` cap (`branching_archive.py:1072-1077`). `_try_resume` overwrites `rank_by`, `margin_threshold` and dedup from the checkpoint. A genome in two niches can cost a branch slot via `used_genome_ids`.

### Checked and clean

NEAT core under fuzzing (3 seeds x 60 generations at high structural-mutation rates: no cycles, parallel edges, dangling endpoints or innovation collisions; caps held). `clone()` deep-copies on every archive, elite and burst-seed path. `render_batch`, `render_single_reference` and `render_weight_batch` agree to 4.5e-5 with finite output in [0, 1]. `rebase_burst_genome_to_outer_tracker` preserved phenotype over 20 fuzz cases. Gumbel-top-M, z-scoring and the adaptive-beta bisection are correct when at least M scores are finite. `BranchingEvolutionRunner` resume state coverage looks complete on reading.

## E. LLM observer, teacher, engine (`llm_efe_picbreeder/src/.../observer`, `teacher`, `engine`)

No CRITICAL or HIGH defects reported. Probes ran on CPU with `transformers`, `huggingface_hub` and `safetensors` stubbed; nothing was run on a real LLM or SAE checkpoint.

### E1. Non-finite residual rows get finite, top-ranked BALD and win parent selection (MEDIUM, executed)

`observer/rff_blr_batch.py:166-189, 266-270`; same pattern in `observer/baselines.py:158-162, 404-427, 768-791`; root cause at `src/efe_picbreeder/observer/rff_blr.py:110-115`. `features` applies `nan_to_num -> 0`, so a NaN row becomes $\psi(0)$, which is finite, and `finite_mask` is always true for it. The base observer masks such rows to `-inf` (VC-04); the three LLM-side RFF observers guard only `update()`. Probe (d_in=40, d'=16, p=128, V=2, 20 warm-up updates): the NaN row scored BALD `0.6309` against a best finite `0.1727`. On the engine path (`pragmatic_scores`, `stochastic=True`) the NaN candidate was selected in 200 of 200 seeds for each of the frozen, raw and online observers. `update()` then drops it, so the genome breeds without the posterior contracting on it. Engine reachability is conditional: `PureTorchSAE` JumpReLU maps a NaN hidden state to zero activations so the pragmatic score stays finite, while a ReLU SAE or a DiffMean probe propagates NaN and excludes the row by accident.

Fix: compute `raw_finite` once in a shared helper, AND it into `finite_mask`, and return `-inf` from `score()`.

### E2. Frontier pool ranks by stale BALD, freezes, and admits tail-NLL-unverified candidates (MEDIUM, executed and read)

`engine/branching_archive.py:322-329, 404-408`; caller `engine/cascading_exaptation.py:1690-1703`. The posterior covariance is Loewner non-increasing, so BALD at a fixed point only falls. Simulation with the real observer and archive (48 candidates and 12 winners per generation, `max_frontier_size=64`, 40 generations) gave admissions per generation `[48, 32, 7, 3, 0, 0, 0, 1, 0, ...]`, none after generation 7. Frontier admission requires only `r_nat >= min_r_nat`, and candidates outside the top-K set carry `r_nat_final == r_nat_pre` with no NLL term, so all 48 generation-0 candidates enter unverified and are never displaced. This contradicts the comment at `cascading_exaptation.py:1092-1094`. Same mechanism as D2.

### E3. SAE is forced to the LLM dtype; the bf16 fused concept path loses 8-15% of activation magnitude when an input offset cancels (MEDIUM, executed on synthetic weights; magnitude on real checkpoints unmeasured)

`teacher/llm_sae_encoder.py:229`; `teacher/pure_sae.py:175-181, 225-234`. The fused path folds $b_{\text{eff}} = b_{\text{enc}} - b_{\text{dec}} W$ in float64, casts to bf16, then computes $x W_{\text{eff}} + b_{\text{eff}}$ in bf16; when $x \approx b_{\text{dec}} + \delta$ the terms cancel and the absolute error scales with $u_{\text{bf16}} |b_{\text{dec}} \cdot w_k|$ (Higham 2002, section 3.1).

| SAE configuration | Offset ratio | Fused median err / median act | Fused flips | Unfused median err / median act | Unfused flips |
|---|---|---|---|---|---|
| ReLU, `apply_b_dec=True`, centered (jbloom GPT-2 flags) | 3 | 0.083 | 2.2% | 0.018 | 0.5% |
| same | 10 | 0.149 | 4.5% | 0.041 | 0.85% |
| same | 100 | 0.114 | 8.2% | 0.030 | 0.46% |
| JumpReLU, `apply_b_dec=True` (chanind flags) | 10 | 0.011 | 0.36% | 0.008 | 0.23% |
| same | 100 | 0.093 | 3.4% | 0.085 | 2.6% |
| JumpReLU, `apply_b_dec=False` (Gemma Scope flags) | all | 0.002 | <=0.05% | 0.002 | <=0.05% |

The Gemma Scope configuration is clean at every ratio. Fix: keep SAE buffers float32 and cast the residual, or evaluate the fused `addmm` in float32.

### E4. Suspicion: whitening, lengthscales and DiffMean nulls are fit on unwrapped residuals and applied to wrapper-conditioned residuals (MEDIUM, read-only plus synthetic)

`engine/cascading_exaptation.py:319`; `teacher/concept_curator.py:321-329, 363, 560-562`; fit site `scripts/run_phase5b_tier2_and_horizon.py:1604-1615`. The fit uses `prefix_kv=None` at `max_length` 64 or 96; the engine transforms per-view residuals conditioned on a wrapper prefix at `max_length=128`. The isotropy diagnostics are computed on unwrapped residuals only. The real wrapper shift was not measured. A synthetic common shift of one typical radius raised the mean random cosine from 0 to 0.32 and compressed the median chordal distance from 1.414 to 1.159.

### Low

E5: `stochastic=True, seed=None` gives identical Gumbel noise on every call, since a fresh unseeded `torch.Generator()` is deterministic (`rff_blr_batch.py:255-259`; `baselines.py:152-156, 1052-1054, 1391-1393`; the engine always passes a seed). E6: `WhitenedAsalKnnObserver` ranks a NaN candidate first when deterministic and without pragmatic scores (`baselines.py:1049, 1062`). E7: `judge_context_tokens` reports the previous prefix length (`baselines.py:1459-1464`). E8: the unigram-repeat guard in `compute_ngram_repetition` is unreachable for the default `ns=(2, 3)` (`teacher/discrete_eot.py:85-99`).

### Checked and clean

BLR precision and Woodbury updates agree ($\lVert \Sigma \Lambda - I \rVert_{\max} = 2.2 \times 10^{-15}$ at condition number 105); Woodbury drift after 49 unrefreshed rank-12 updates is $3.75 \times 10^{-14}$ relative; sequential BALD gains sum to the exact joint batch BALD to 16 digits; RFF sampling and scaling; frozen whitening rank guard; online whitening floor (LC-08); IsoScore algebra; top-q pooling; hook layer indexing, BOS/pad masking and tail-NLL alignment on reading (KV-cache behavior under real `transformers` not executed).

## F. LLM plasticity, Paper 4 (`llm_efe_picbreeder/src/.../plasticity/`, P4 scripts and configs)

Read in full: the six library modules, both YAMLs, and the split builders and leakage verifier. Skimmed: `run_p4_plasticity_diag.py`, `run_p4_phase0_preflight.py` and the tests. Not read: the wrappers `run_p4_all_gemma{2,3}.py` and the registered plan `02_math_and_benchmark_plan.md`.

### F1. P4-H4 criterion c3 ("clean W2 gradient-support overlap") is fixed by the mask, not measured (HIGH, executed)

`plasticity/p4_runner_core.py:3407-3429`, scored at `:3945-3946, 3973`. The clean branch of `_compute_c3_mechanistic_grad_audit` zeroes every input block except task $t$ and forces `any_clean = 1`, so the W2 gradient support is `mask2 & (hidden units fed by input block t)`, a function of topology and seed only. Rebuilt from `_build_shared_bank_masks` alone, with no model and no data, for the five seeds: UFR 0.0000 ± 0.0000, bridge5 0.2320 ± 0.0176, randsparse 0.9551 ± 0.0196, dense 1.0000. The tracked summaries report exactly these values on both models (`rsp_clean_w2_overlap` mean 0.95507, sd 0.01955, identical for Gemma-3-1B and Gemma-2-2B). The measured quantity `live_w2_support_overlap` is 0.400 and 0.333 for UFR, either of which fails the `< 0.15` threshold. `PLASTICITY_README.md` sections 3.3 and 4 report "0.000 versus 0.955, criterion c3 passes" as a result.

Fix: score c3 on `live_w2_support_overlap`, or relabel the clean number as a structural property of the masks and remove it from the pass criteria. Falsified by a seed or model where the clean overlap differs from the mask-only value, or a pre-registration defining c3 as a topology invariant.

### F2. BF16 guard does not cover the headline metrics (HIGH, code path read; run JSONs inspected)

`plasticity/dark_matter_audit.py:564-565, 499-524, 624-643`; callers `p4_runner_core.py:859-953, 1706-1714, 2696-2751`. `eval_continuation_split` defaults to `force_consensus=False`, so every Top-1, Lift, BWT and FgtKL number is a single BF16 pass checked only for non-finite values, |logit| > 300, or |lift| > 25 nats. The off-topic and base passes do run consensus and log 189 (Gemma-3-1B) and 170 (Gemma-2-2B) `consensus_mismatch` events, of which 25 and 28 differ by at least 1 logit and 18 and 6 by at least 100. A 1 to 25 logit glitch in a continuation eval passes undetected; FgtKL values of 0.01 to 0.05, the denominators of the "27x to 130x less forgetting" ratios, are at the scale one glitched token in about 100 can move. When the two rechecks disagree the fallback is one further pass with only `lm_head` in FP32, returned without a recheck.

Fix: run consensus on continuation evals or evaluate the tail in FP32. Falsified by re-running one seed's continuation evals with `force_consensus=True` and finding no mismatch above 1e-3 with unchanged FgtKL and Top-1.

### F3. Dark-matter cos / sin² has no null baseline, and the reported values are close to chance (MEDIUM, executed)

`dark_matter_audit.py:79-147, 257-264`; thresholds at `p4_runner_core.py:3821-3822, 3845`; H5 at `:4084-4104`. The decomposition is correct (SVD basis, rank-revealing, Pythagorean identity holds). A random direction against 256 unit atoms through `compute_orthogonal_decomposition` gives:

| d_model | random cos | random sin² | reported KV-free cos | reported KV-free sin² |
|:--|--:|--:|--:|--:|
| 1152 (Gemma-3-1B) | 0.472 | 0.777 | 0.5185 | 0.7306 |
| 2304 (Gemma-2-2B) | 0.334 | 0.888 | 0.3897 | 0.8477 |

The H2 pass threshold (sin² ≥ 0.58) and kill threshold (< 0.20) are both cleared by an arbitrary vector, and the H5 comparison (cos256 0.390 vs 0.397) is two numbers about 0.06 above the same null. The null is the analytic $\cos^2 \approx \mathrm{rank}/d$. Fix: score the excess over that null.

### F4. C2 "zero-retrain" ablation arms report forgetting against a different arm's logits (MEDIUM, read-only)

`p4_runner_core.py:2832-2895`, called at `:3113-3125, 3200-3212`. For `pure_sae_soft_key`, `pure_lda_key`, `grace_tight_key`, `grace_loose_key`, `grace_codebook_loose`, `final_forget_kl_t1_t11` is the KL between logits under the swapped router and the hybrid arm's `ref_logits_at_diag`, so it measures router-swap divergence plus forgetting; BWT subtracts the hybrid arm's diagonal accuracy and CurT1 is copied from it. README section 3.2 lists their FgtKL (1.69 to 3.67) in the same column as trained arms.

### F5. Token-decay "4-token parity" cannot fail, and decay-arm rows are copies (MEDIUM, read-only)

`p4_runner_core.py:1603-1657, 2412-2423, 3068-3072, 3833, 3842`; `trigger_routing.py:248-264`. Prediction positions are `p_last .. p_last+3`, decay is exactly 1.0 for offsets ≤ 3, and the only decayed position is never scored and is causally downstream. The H2 sub-criterion `max(kv_dec_drop) <= 0.005` is always true. The `*_decay` arm summaries are `dict(...)` copies of the non-decay arm; only generated-text fluency is measured for decay.

### F6. Leaky-split "GO" diagnostic is still tracked, and its script still reads the Paper 3 Suite B JSON (MEDIUM, read-only plus file inspection)

`scripts/run_p4_plasticity_diag.py:112, 2821-2825, 2997-3001, 3440-3446, 3566, 3589`; tracked `outputs/p4_plasticity_diag/`. The tracked summary is timestamped before the clean re-run and recommends "GO" with CurT1 0.793 (SAE) and 0.855 (KV), where the clean 5-seed runs give 0.37 to 0.41. README section 5 says earlier leaky-split runs were deleted. The script hard-codes baseline numbers as string literals, hashes prompts only in its leakage check, and carries private copies of `SafeTailEvaluator` and `compute_dark_matter_audit` (QR, no rank handling) that the remediation did not touch.

### F7. Resume caches have no fingerprint (MEDIUM, read-only)

`p4_runner_core.py:3628-3633, 4438-4440, 4343-4357`; `run_p4_plasticity_diag.py:3043-3056`. `*_blind_audit.json` is reused whenever the seed list matches, so re-running one seed leaves the fluency audit stale under `--suite all --resume`. Per-seed JSONs are skipped on existence alone. No evidence was found that a stale audit was actually used.

### F8. README explanations of H4 and H1 do not match the scorer (MEDIUM, read-only plus `summary.json`)

`p4_runner_core.py:3759-3760, 3954-3968`; `PLASTICITY_README.md` section 4. The README says Adam UFR "forgets only 1.34x and 1.68x less, below the required 2x"; the code requires `>= 1.5`, which Gemma-2-2B's 1.68 passes (it fails on `diff_mean >= 0.08` and the dense ratios). On Gemma-3-1B `ufr_vs_rsp_adam_fkl_ratio` is 0.717, so random-sparse has lower FgtKL than UFR, which the README does not mention. The README attributes the H1 failure to Lift peaking at m64; the code tests per-seed CurT1 `m16 < m64 < m256` (0/5 and 3/5).

### Low

F9: `theorem1_bound_pass` is a tautology (`dark_matter_audit.py:189-195`): `op <= frob <= sqrt(m_i m_j) * max|entry|` holds for any matrix, and blocks of duplicated atoms with `sigma_min = 0` still return 1.0 (executed). F10: preflight gates do not exercise the benchmark's paths (`run_p4_phase0_preflight.py:144-174, 218-229, 552-558`); the dormancy gate uses `task_taus.fill_(1e6)` so KL = 0 is forced. F11: config keys never read (`suite_c*.max_target_tokens`, `suite_c3.max_length`, `suite_c2.gen_batch_size`, `stats.seed_ddof`, `stats.alpha`, `model.auditors`, `primary_sae.layers`, `apply_b_dec_to_input`, `center_input_mean`, `experiment.preflight_dir`, `multilayer_rho_cap` on Gemma-2-2B) and literals with no key (`l1_radius_only` lr 0.015 at `:2194`, `leaky_ste_eps=0.05` in the gradient audit); no current value differs from its literal. F12: `mismatches_caught` is never incremented and reads 0 beside 140-plus logged mismatches; events are truncated to 50 per seed; the README's "repaired 252 of 7,160" counts 172 unverified FP32 fallbacks; `register_task` calibration values are discarded (`p4_runner_core.py:307-331, 2192, 2222`). F13: blind ME-PPL and the fluency pass rule use NLL over prompt plus completion (`dark_matter_audit.py:1190-1216`), which dilutes arm differences; no arm-identity leakage.

### Suspicions

Router scale floor `scale = max(1e-3, pos_med - tau)` (`trigger_routing.py:713, 998, 1326`) would let a task with `tau >= pos_med` dominate the argmax; calibration values are not logged, so occurrence cannot be determined. The multi-layer arm's WikiKL (0.0077 vs 0.0021) may include a path difference between HF hidden states at L13 and cached-prefix base logits. FP32-head logits are compared against BF16-head base logits after a fallback.

### Checked and clean

Hook indexing (`hidden_states[l+1]` matches the resid_post hook on layer `l`); hooks removed in `finally`; BOS and pad excluded from content masks; left-padded generation and right-padded scoring with correct prediction positions; gates bitwise zero when dormant; sign-flip, Wilcoxon and bootstrap implementations; `ddof=1` throughout; None-safe aggregation keeps `n_valid` and `n_total` separate; batch-sampling seeds paired across arms; shared-bank mask edge counts matched across topologies. Weight restoration between arms rests on the context-manager structure and was not traced through `ContinualTailLoRA.attach/detach`.

## G. LLM grafting, Paper 3 (`llm_efe_picbreeder/src/.../grafting/`, P3 scripts and configs)

Not reviewed in depth: `test_p3_grafting.py` beyond lines 780-947, `run_p3_phase0_sanity.py` beyond split usage, `atom_curator.py` beyond scoring and selection.

### G1. README headline tables are pre-remediation artifacts (CRITICAL, executed on git log, JSON and logs)

`GRAFTING_README.md:7, 50-154`; `outputs/p3_suite_b_gemma3_1b/summary.json`; `outputs/p3_suite_b_gemma2_2b/summary.json`; `tests/test_audit_p3_p4_regressions.py:893-894`. All P3 `summary.json` files and the README were last committed in `fa6ee1d`. Remediation commit `03d568b` then changed `benchmark_suites.py`, `baselines_graft.py`, `tail_runner.py`, `null_anchor_efe.py` and all five P3 scripts; no P3 output or the README has been touched since. The pre-fix B-suite generators cycled 8 framings over a small fixed pool of `(obj, continuation)` targets, so test continuations repeated train continuations verbatim, while the README still states "Zero-leakage (SHA-256 verified 0 train/eval overlap)". The repo's own regression test asserts that Paper 4 must never load pre-fix Paper 3 JSONs. The untracked Gemma-3 re-run on the fixed code (`outputs/wave_c_p2_p3_reverify/parts/p3b2_gemma3_1b.json`, 5 seeds) moves the baselines:

| Arm (Gemma-3) | Metric | README | Fixed code |
| :--- | :--- | :---: | :---: |
| `continual_olora_qv` | current top-1 | 0.808 | 0.396 |
| | current lift (nats) | +4.39 | −0.89 |
| | T6 wiki KL | 0.076 | 0.217 |
| | BWT top-1 | −0.372 | −0.068 |
| | intruder count | 0.11 | 2.15 |
| `loreft_r4` | current top-1 | 0.530 | 0.380 |
| | current lift (nats) | +2.86 | −2.35 |
| | forget KL | 1.04 | 6.14 |
| | intruder count | 4.20 | 0.00 (now hardcoded) |

Every Suite B ratio in the README (681x-3,672x, 24.5x-2,145x, 5.26x-24.8x) and the "30%-48% of unrestricted baselines" figure rest on the leaky splits. Suite A's dataset was not changed by `03d568b`, but its scripts and library were, so those tables are unverified against current code.

Fix: re-run Suite A, B1 and B2 for all arms on both models from current HEAD without `--resume`, regenerate the README from those files, and mark the current tables as pre-fix until then. Falsified by a fresh no-resume run reproducing the README Suite B table within seed SD.

### G2. `--resume` skips on file existence only, and every README command passes it (HIGH, read-only)

`scripts/run_p3_suite_b_gemma3.py:3387-3404, 3475, 3504, 3543-3551, 3566-3575`; `run_p3_suite_b_gemma2.py:4133-4140`; `run_p3_suite_a_gemma3.py:3190, 3244`; `GRAFTING_README.md:38-43`. The Gemma-3 Suite B payload stores no step counts, learning rates, config hash or commit. With the committed outputs present, the README commands recompute nothing and write a new `timestamp_utc` at aggregation. Suite B loads Suite A `checkpoints/seed_*.pt` (`:1384, 1700`) with no version check, so a fresh Suite B run still warm-starts from pre-fix Suite A state. Aggregation reads `suite_b1` from the copy embedded in `seed_{s}.json` (`:3547`), so re-running `--stage b1` then `--stage aggregate` reports the old B1.

### G3. Forgetting ratios compare an arm that did not move with arms that did (HIGH, executed on the pre-fix `summary.json`)

`run_p3_suite_b_gemma3.py:2037-2046, 2077-2079, 2709-2711`; `GRAFTING_README.md:61, 126-154`.

| Arm | Current lift T1-T6 (nats) | Current top-1 | Forget KL | Forget KL per nat of lift |
| :--- | :---: | :---: | :---: | :---: |
| `ufr_efe_graft_adam` | +0.0020 | 0.254 | 0.0007 | 0.35 |
| `ufr_efe_graft_sgd` | +0.0017 | 0.253 | 0.0006 | 0.35 |
| `dense_mlp_1216` | +0.174 | 0.260 | 0.0151 | 0.087 |
| `continual_olora_qv` | +4.39 | 0.808 | 1.95 | 0.44 |
| `continual_lora_qv` | +4.57 | 0.841 | 2.74 | 0.60 |

`static_caa` scores 0.255 top-1, so about 0.25 is the unedited floor and the UFR arms sit on it. Forget KL is the KL between logits at the diagonal and logits later, which is near zero for any arm whose function barely changes. Normalized by lift, the UFR arm forgets about 4x more than the dense MLP and about the same as O-LoRA. Fix: report forgetting at matched current-task lift and print base top-1 and lift beside every arm.

### G4. On the fixed splits both unrestricted baselines end below the frozen base, with no model selection (HIGH, executed on reverify JSON and log)

`run_p3_suite_b_gemma3.py:1967-2005, 3344-3347`; `configs/p3_gemma3_1b_full.yaml`; `grafting/benchmark_suites.py:1025`. Held-out current-task lift is −2.35 ± 0.24 nats for `loreft_r4` and −0.89 ± 0.19 for `continual_olora_qv` while train CE falls from about 6.4 to 0.66. Each task builds a 16-item `val` split that no P3 script reads; no arm has early stopping or learning-rate selection. A baseline 2.3 nats worse than doing nothing on held-out log-probability is mis-tuned, and its forget KL of 6.1 is the numerator of any "Nx less forgetting" claim.

### G5. The reverify script compares fresh arms on new data with stale arms on old data (HIGH, read-only plus logs)

`scripts/run_wave_c_p2_p3_reverify.py:839, 976-991, 1083-1085, 1133-1148`. Only `continual_olora_qv`, `static_caa` and `loreft_r4` are re-run; `prefix_reference_arms` copies the UFR arms and `continual_lora_qv` from the pre-fix `summary.json`, whose task sets differ. The Gemma-2 path uses `steps_per_task` 40 and `off_batch_size` 8 where the README run used 24 and the script default is 4. `outputs/wave_c_p2_p3_reverify/logs/p3b2_g2.log` stops at seed 42 warm-start with no `p3b2_g2_seed*.json`, so the Gemma-2 re-run is incomplete or was still running.

### G6. P3-H1 is scored by different rules on the two models, and the Gemma-2 rule passes when the control fails (HIGH, read-only plus README numbers)

`run_p3_suite_a_gemma2.py:1633-1637, 2778-2797, 2417, 1421-1456`; `run_p3_suite_a_gemma3.py:1441-1461, 2405-2455`. Gemma-2's `h1_beats_sp_3x` is true whenever the soft-prompt control's fluency-conditional test lift mean is `<= 0.0`. That control has test lift −1.61 and PPL 1.71x, so the "GO" is granted by a diverged control against a UFR lift of +0.0174 nats. Gemma-3 requires `raw_float_ratio >= 3.0` on a different statistic (0.86x) and is "NO-GO". The control recipe also differs between models (lr 0.15, init scale 0.5, 30 steps, clip 2.0 against lr 0.08, init scale 0.10, 45 steps, clip 5.0). Gemma-2's cross-family check is an OR over four one-sided tests at p ≤ 0.10.

### G7. Eval guard is outcome-conditional and asymmetric across arms (MEDIUM, executed on `summary.json`)

`run_p3_suite_b_gemma2.py:522-536, 558, 1111-1116, 1219-1220, 1439-1446`; `run_p3_suite_b_gemma3.py:345-352, 1232, 1325`. Gemma-2 recorded 174 retries, 26 pass-to-pass mismatches and 30 FP32 fallbacks in 6,158 calls, including `softcap_exceeded(4832.00)` with a pass-to-pass difference of 4813 on identical input. Bounded-span arms are re-measured above lift 1.5, row KL 0.35, forget KL 0.05 or wiki KL 0.035; unbounded arms only above lift 6.0, KL 4.0, forget KL 4.5 or wiki KL 0.80. A sub-threshold glitch stays in a baseline's forget KL and is re-measured for the proposed method. Gemma-3 training loops have no guard; Gemma-2 loops `continue` silently on bad logits without counting skipped steps.

### G8. "0.000 orthogonal leak" is measured on an FP32 recomputation that never runs through the model (MEDIUM, executed on synthetic data)

`run_p3_suite_b_gemma3.py:1108-1116, 1155, 1164`; `run_p3_suite_b_gemma2.py:1025-1036, 1095`; `grafting/sae_span_graft.py:512-513`. The real forward adds `dh.to(bf16)` to a BF16 `h`. With d=1152, K=8 and Gaussian `h`, the realized delta `(h+dh) − h` in BF16 has orthogonal leak 4.3% at rho 0.0382, 6.5% at 0.0255, 16% at 0.01 and 46% at 0.003, against 5e-7 for the FP32 recomputation. LoReFT's leak in Gemma-3 uses the realized BF16 difference (`:1118-1119`), so arms are not measured alike. LoRA/O-LoRA leak is the literal `1.0` and LoReFT intruder count the literal `0.0`, which README section 4.5 cites as measured. Magnitudes need one pass on real cached activations.

### G9. Off-topic PPL ratio scores `<pad>` as a target in all four scripts (MEDIUM, executed; LG-07 fixed only in the library)

`run_p3_suite_b_gemma3.py:568-590`; `run_p3_suite_a_gemma3.py:1911-1929`; `run_p3_suite_b_gemma2.py:609-629`; `run_p3_suite_a_gemma2.py:433`; fixed version at `grafting/atom_curator.py:232-234`. The local copies use `has_next = valid_mask & (pos+1 < seq_len)` with no attention-mask check, so the last valid position of any row shorter than the batch maximum has a pad as its next token. This feeds every "A-Off PPL", "max PPL" and "|ΔPPL_off| ≤ 0.88%" number.

### G10. KL values at the 1e-4 scale sit at the BF16 logit-rounding floor (MEDIUM, executed on synthetic data)

`grafting/tail_runner.py:626-634`; `run_p3_suite_b_gemma3.py:3414`; `GRAFTING_README.md:126-127, 148`. Rounding both logit sets to BF16 at V=20,000 turns a true KL of 3.3e-7 into 2.1e-5 and 3.0e-5 into 1.5e-4. The UFR T6 wiki KL (0.00011, 0.00023) and forget KL (0.0006-0.0007) are in that band, so the denominators of the "721x" and "2,145x" ratios are precision-limited. Fix: evaluate the final norm and `lm_head` in FP32 via the existing `_forward_tail_fp32_lm_head`.

### G11. Config keys and flags accepted and ignored (MEDIUM, read-only)

`run_p3_suite_a_gemma3.py:3111-3139`; `run_p3_suite_b_gemma3.py:3324, 3338-3351`; `run_p3_suite_a_gemma2.py:3329, 3346`; both `p3_*_full.yaml`. Gemma-3 Suite A reads only `seeds`, `num_threads`, `gen_max_new_tokens`; the YAML's `suite_a`, `graft` and `observer` blocks are dead and the baselines train 40, 32 and 30 steps from argparse defaults. Gemma-3 Suite B gives `--b1-steps` a default of 60 so the `is None` fallback at `:3350` never fires. The README commands override the YAMLs (Gemma-2: 16 outer generations and 45 baseline steps against YAML 50 and 100).

### G12. The Gemma-2 and Gemma-3 Suite B scripts are different experiments (MEDIUM, read-only)

`run_p3_suite_b_gemma2.py:1385-1395, 1428-1436, 1464, 1333-1335, 1365`; `run_p3_suite_b_gemma3.py:1239-1244, 1321-1328, 1143`. They differ in dormancy margin (per-channel `clamp(max_off_0 + 0.01, min=tau_margin)`, which can exceed `tau_gate` 0.15 and makes the dormancy loss zero at initialization by construction, against a fixed 0.10), cold-start STE (selective against global leaky), batch size (8 against 16), gradient-clip schedule, intruder-audit layer coverage, non-finite-step handling and summary schema. The README presents Gemma-2 as a cross-architecture replication.

### G13. n=5 covers optimizer and evolution randomness only, and the tests cannot reach two-sided 0.05 (MEDIUM, read-only)

`run_p3_suite_b_gemma3.py:3371-3380, 2470, 2790-2792`; `run_p3_suite_a_gemma3.py:3160, 3182`. Every seed uses `build_suite_a_dataset(seed=42)`, one atom bank and identical test prompts; deterministic arms show SD exactly 0. The exact sign-flip test at n=5 has a two-sided floor of 0.0625; the README reports the one-sided floor 0.0312 across dozens of comparisons with no multiplicity correction. The H5 verdict takes the better of the Adam and SGD arms after the fact.

### G14. The zero-leakage audit is hash-only; shared scaffolds and duplicated test items pass it (MEDIUM, executed)

`grafting/benchmark_suites.py:1031-1061, 1521-1670`; `run_p3_suite_b_gemma3.py:461`. On the fixed splits: T3, 100% of test continuations share their first two words with train and only the first 4 continuation tokens are scored; T2 and T4, 100% share the first word and 32/32 test prompts reuse a coined entity seen in train; T5, 88% share the first word. Each 32-item test set is 16 unique continuations under two framings. The B1 compatible test set is a subset of the B2 T1 test set.

### Low

G15: `RandomSparseMaskControl` matches the layerized port's edge count with a per-layer floor (104/88 parameters against 51/37 for the sparse DAG), and no code equalizes compute between evolutionary arms and 30-45-step baselines (`grafting/baselines_graft.py:874, 917-969`). G16: the fused-batch parity assert allows 5e-2 while its comment says "< 1e-4"; the Gemma-2 non-finite check block is pasted twice.

### Suspicions

Gemma-2's `--rho-cap 0.10` is a manual flag while the same script's headroom ablation evaluates a rho grid on test data; the value is close to the Gemma-3 formula (0.0975), so this may be benign. The sign of the FP32-fallback bias in G7 was not measured.

### Checked and clean

Hooks removed in `finally`; LoRA attach/detach restores base modules including on exception; O-LoRA cumulative `frozen_delta`, fresh `(A, B)` per task and the orthogonality term against all prior `A`; LoReFT law and parameter count; BOS/pad exclusion and label shift; token-weighted CE masking; every arm reloads its T0 state per arm and seed; shared minibatch order across arms; Suite A selection reads no test split; LoRA rank-4 parameter counts reproduce.

## H. Visual observers, encoders, hybrid EFE (`src/efe_picbreeder/observer/`, `encoder/`, `app/hybrid_efe.py`, `config.py`)

Process note: this investigator exceeded its compute cap once. Its first RFF-versus-exact-GP script included a p=8192 arm, ran past the 180 s tool timeout on 4 threads, and was moved to the background; the investigator killed it (PID 15316, `python chk2.py`). The scratch directory was shared, a sibling investigator had overwritten `chk2.py` in the meantime, and this investigator then ran a `sed -i` on that file with no matching pattern. No repository file was involved. A later RND check took about 18 s.

### H1. RFF-BLR epistemic variance collapses for novel points; the observer is not the "exact online GP" the docs claim (HIGH for the scientific claim; executed on synthetic embeddings)

`observer/rff_blr.py:150-154, 223-225`; claim in the module docstring `:16-21` and `ARCHITECTURE.md:205, 222`. The code implements the stated formulas correctly; the defect is the finite-rank model against the claimed guarantee. Setup: d=384 unit-sphere points with pairwise cosine about 0.3, default lengthscales, `sigma0_sq=0.05`, `alpha_jit=0`, p=1024, updates of 8 winners. Mean epistemic variance at novel / near (cosine 0.97 to a seen point) / seen probes:

| N observations | Exact GP (same kernel) | `RffBlrObserver` p=1024 |
|---|---|---|
| 200 | 0.620 / 0.179 / 0.046 | 0.484 / 0.145 / 0.045 |
| 1000 | 0.538 / 0.170 / 0.046 | 0.118 / 0.054 / 0.035 |
| 2400 | 0.486 / 0.165 / 0.045 | 0.031 / 0.022 / 0.019 |

At 2400 observations (the default 300 generations at 8 parents) the novel-to-seen variance ratio is about 10.7 for the exact GP and 1.6 for the observer. Each unrelated observation removes variance at every other point through spurious feature correlations of order $1/\sqrt{p_\ell}$, so the epistemic variance tends to about $\sigma_0^2 p / N$ regardless of novelty. With `alpha_jit=2` the aleatoric term then varies across candidates by more than the compressed epistemic spread, so late-run BALD ranking is driven mostly by `jitter_var`; z-scoring hides the collapse in magnitude. This is the known variance-starvation behavior of finite random-feature posteriors once $N \gtrsim p$.

Fix: raise `rff_dim` well above the expected observation count, or keep an exact kernel posterior over the winner archive (N in the low thousands is cheap), and reword "exact GP / infinite exact memory" to "exact for the p-dimensional BLR". Falsified by logging novel-versus-revisited epistemic variance on real DINOv2 CPPN embeddings from a 300-generation run and finding the ratio near the exact-kernel GP's; real embeddings may have lower effective rank than the synthetic ones.

### H2. RFF-BLR on unnormalized pixel embeddings barely generalizes (MEDIUM, executed)

`app/hybrid_efe.py:289-293` (`PixelEncoder(target_size=16)`, `normalize=False` from `encoder/pixel.py:25`) feeding `RffBlrObserver` at `:333`; the same pairing is reachable via `engine/runner.py:140-145, 157-168`. Images A and B with cosine 0.9986 have raw L2 distance 1.18, and after 20 updates on A only BALD for A / B / unrelated C is 0.024 / 1.449 / 1.521; with L2-normalized pixels it is 0.024 / 0.088 / 1.328. On raw pixels the observer learns only exact repeats, and `jitter_var` is no longer in [0, 1]. The VC-01 fix (correct for `PixelSurprisalObserver`) left this pairing miscalibrated.

### H3. `compute_hybrid_scores` yields NaN at `lambda_prag = 0` when a candidate is non-finite (LOW-MEDIUM, executed; incomplete VC-06)

`app/hybrid_efe.py:120`; telemetry at `:528-533, 584-590, 610-617`. `0 × -inf` gives NaN in `hybrid`, and NaN/-inf go into `history` and `get_state_summary()`. Selection is safe. This supplies the production path for the B-section suspicion that non-finite scores make every `/api/hybrid/*` call return 400 (`server.py:663`), conditional on an encoder emitting a non-finite embedding.

### H4. `BaseObserver._resolve_update_args` treats a Python-int index as the generation and updates on the whole batch (LOW, executed; latent)

`observer/base.py:91-92`. `RffBlrObserver.update(batch_of_10, 3)` assimilated all ten candidates.

### H5. `EncodedBatch.select` silently mis-indexes boolean masks (LOW, executed; latent)

`encoder/base.py:58-59`. A bool mask is cast to long and used as indices 0/1.

### Suspicions (read-only)

Negative `lambda_epi`/`lambda_prag` turns the `-inf` exclusion sentinel into `+inf` (`semantic_efe.py:541-542, 703-710`; no sign validation in `config.py:149-150`). `backend: clip` inherits the DINOv2 default `model_name`, and `dinov2_clip` ignores a `model_name` without "+" (`config.py:97`; `engine/runner.py:119-131`). `_extract_dino_subbatch` falls back to the joint DINO+CLIP `jitter_var` when views are absent (`semantic_efe.py:451-452`). Minor: `hybrid_efe.py:290-292` ignores `EncoderConfig.pixel_downsample_size`/`pixel_normalize`; `replay.py:184` forces one new sample at `new_fraction=0`; `replay.py:99-102` ignores `view_dim`; `baselines.py:338-341` saves `static` and never restores it; `rnd_ensemble.py:449-457` returns un-cloned live tensors in its state.

### Checked and clean

Woodbury and precision updates (max deviation 1e-14 after 300 rank-8 updates); BALD forms for RFF and the RND moment-matched bound against `ARCHITECTURE.md:216, 229` and `RESEARCH_NOTES.md:91, 111`; RND as an epistemic proxy (BALD on trained points fell 37.9 to 0.69 while novel points stayed near 34); reservoir sampling and the 50/50 replay split; RFF feature map scaling; encoder normalization, view ordering, `jitter_var`, dtype and `no_grad`; every `ObserverConfig`/`EncoderConfig` key is consumed and unknown YAML keys raise.

## I. LLM substrates and diagnostics (`llm_efe_picbreeder/src/.../substrates/`, `diagnostics/`)

Not read: `lexicon.py`, `algo_symbol_circuit.py`, `Track1CircuitEvaluator.evaluate_batch`, `run_track1_evolution`, `run_shared_router_evolution`, the dataset builders, and most of `stitch_macros.py` and `realizer.py` beyond the macro path (the last two were exercised only by fuzzing).

### I1. Concept-DAG realizer crashes on a `MACRO_CALL` whose arg edge was disabled or dropped (HIGH, executed)

`substrates/track2_concept_dag/realizer.py:340, 498-511`; causes at `concept_dag.py:1346-1382, 1545-1598`. `_eval_macro_call` binds only placeholders with an incoming edge; the template still references `-1`/`-2`, so `nodes[node_id]` raises `KeyError: -1`. `mutate_toggle_or_prune` has no `MACRO_CALL` guard (the DSL twin does, at `program_ast.py:1237`), crossover can drop or disable an arg edge, and `validate_dag_invariants` passes these genomes. Fuzz (5 seeds, 25 generations, pop 16, macro extraction every 5 generations, 2000 children per configuration):

| Config | Uncaught `KeyError` in `realize` |
|---|---|
| default | 8 |
| `crossover_rate=0` | 9 |
| `toggle_or_prune_rate=0` | 15 |
| both off | 0 |

`engine/cascading_exaptation.py:1346, 1653` call `hooks.realize_batch` with no handler, so a macro-enabled run aborts mid-evolution. Fix: protect `MACRO_CALL` arg edges in toggle and crossover, check arg count in `validate_dag_invariants`, and give an unbound placeholder a deterministic fallback.

### I2. Continual-edit benchmark: `delta_unrel` is a zero-padded quantity for LoRA and a full vector for the other three methods (HIGH, executed on the helper; caller read)

`diagnostics/compositional_ufr.py:936-941, 1021, 565-596`; same padding at `:773-781`. LoRA builds `diag = torch.zeros((m_dim,))` and fills only the K probed concepts, and `_compute_concept_drifts` averages over all M−1 non-target entries. The production caller `scripts/run_phase3b_deepity_cure.py:1322-1357` supplies `n_edits + 4` probes. With M=128, K=9 and every non-target probe dropping by 0.5, the helper returned `delta_unrel_mean = 0.0315` against a maximum of 0.5, a 16-fold dilution that understates LoRA interference and inflates its `selectivity_ratio`. Fix: restrict the unrelated mask to the probed ids, or score every method on the same object.

### I3. DSL renderer and executor disagree on partially wired `SUB` / `MOD_SAFE` / `IF_GT` (MEDIUM, executed)

`substrates/track2b_dsl/executor.py:172-216` (binds by role) against `:562-576` (binds by sorted position).

| State | Rendered | Executed |
|---|---|---|
| `SUB`, only `arg0=t` | `sin((-t))` | `sin(t)` |
| `MOD_SAFE`, only `arg1=x` | `sin((x%2))` | `fmod(0, ·) = 0` |
| `IF_GT`, `cond` + `else` | `x>0?y:0` | `where(x>0, 0, y)` |
| `IF_GT`, `then` + `else` | `t>0?y:0` | `else` branch always |

In `ast_and_trace` mode the judge reads an expression that contradicts its own trace. Reachable through `mutate_op` on a half-disabled `ADD`/`MUL` and through crossover; in 2400 fuzzed children there were 203 `SUB` nodes with only `arg0`, 102 `MOD_SAFE` with only `arg1` and 23 partial `IF_GT`, all active.

### I4. Prop-6 "awakening" fractions are a tautology under Adam and a different criterion under SGD (MEDIUM, executed for the optimizer identity)

`diagnostics/ufr_suite.py:809-829`; `substrates/track3_shared_bridge/shared_concept_router.py:2205-2232`. The threshold is $|\Delta w| > 0.5 \cdot \mathrm{lr}$. Adam's first step is $\mathrm{lr} \cdot g / (|g| + \epsilon)$, measured at 0.990 to 1.0 of lr for $g$ from 1e-6 to 10, so every weight with a nonzero gradient counts as awakened; Track 3 pre-filters to $|g| > 10^{-10}$, making the fractions about 1.0 by construction. Under SGD the same threshold means $|g_{\text{clipped}}| > 0.5$. `step1_wL_awaken_frac` and `step2_wprev_awaken_frac` in `ufr_suite` are computed over all layers.

### I5. LLM mutator returns the parent text verbatim as a new child labeled with the requested operator (MEDIUM, executed)

`substrates/track2_llm_mutator/llm_mutator.py:777-780, 896-920`. With `generate_fn` returning garbage, `apply_batch_mutations` returned children with `operator='conceptual_bridge'` and `'domain_pivot'` whose text equals the first parent. The only trace is the global `total_fallbacks` counter. The first-try path rejects copies (`:802`), so the fallback reintroduces what validation rejects, and lineage and operator statistics count clones as bridges and pivots.

### I6. `clean_generated_proposition` cuts sentences at abbreviations (MEDIUM, executed; incomplete LS-08 fix)

`llm_mutator.py:294-310`. `"... of the U.S. grow corn and wheat ..."` returns `'Many large farms across the central plains of the U.S.'`; `"... designed by Dr. Hale ..."` returns `'... was designed by Dr.'`. The splitter has no abbreviation guard; `_ends_with_complete_sentence` (`:397`) is applied only in the generation stop loop.

### I7. `run_track2_concept_dag` records a zero-drift step when the target concept has no archive DAG (MEDIUM, executed)

`diagnostics/compositional_ufr.py:787-792`. `key_to_row.get(c_t, 0)` falls back to row 0 and the edit is skipped, so the step is recorded with zero deltas and the text of another niche; aggregates are diluted (2.0 where 4.0 was correct in the test). The phase 3b script guarantees targets are archive keys; the API does not.

### I8. `active_hoyer_sparsity` / `active_monotonicity` are averaged with zeros from invalid sweeps (MEDIUM, read-only)

`diagnostics/ufr_suite.py:361-362, 577-588, 602-604`. The reported values equal the valid fraction times the mean over valid sweeps, so a model whose sweeps more often breach the `r_nat` floor reads as less sparse and less monotone.

### Low

I9: macro rewrite is not lossless off the 3-decimal grid (`program_ast.py:1561-1590, 1830-1854`; a macro from `sin(t*1.2504)` rewrote `sin(t*1.2496)`; evolved genomes are on-grid, and off-grid values enter via `with_param_value` at `scripts/run_phase6_track2b_dsl.py:726`). I10: `parity_reached` uses OR where the stop criteria use AND (`diagnostics/layerize_dag.py:739`). I11: `worst_execs` is the first degenerate view and not the worst (`alpha_eot.py:601-603`). I12: the DSL text registry is keyed by canonical text, so distinct programs alias in `trace_only` mode (8 of 257 texts shared across structural hashes; `alpha_eot.py:418, 688-694`). I13: the scrubber's single-lemma guard is defeated by e-final stems (`sae_scrubber.py:177-185`). I14: `except (AttributeError, TypeError, RuntimeError): pass` in `llm_mutator.py:577-586` silently switches to a different sampler. I15: `load_multidomain_corpus` silently swaps WikiText for a templated synthetic corpus (`concept_routing_dag.py:846-876`). I16: `torch.manual_seed(seed)` as a side effect without `fork_rng`, and LoRA detach does not restore `requires_grad` (`compositional_ufr.py:890, 299-300, 427-430`; `shared_concept_router.py:1523`). I17: `min_words` is a dead parameter (`llm_mutator.py:262`).

### Suspicions

Track-2 "library" drift is zero by construction with isolated per-niche DAGs (`compositional_ufr.py:801-833`). The `sp_vocab` check inspects only the first 500 vocabulary keys (`sae_scrubber.py:292`). The logit-lens boundary test depends on `decode([tid])` keeping the leading space (`sae_scrubber.py:310, 340-345`). `_unit_sym_energy_eq42` on raw neurons is uncentered (`ufr_suite.py:150-166`). `scripts/run_phase3b_deepity_cure.py:1362-1373` swaps in the pre-evolved elite text, so Track-2 `delta_target` in that table is score(elite) minus score(neutral seed).

### Checked and clean

2400 fuzzed DSL children passed `validate_program_ast` with no executor exception and no on-grid rewrite-parity failure; 2000 fuzzed concept-DAG children passed `validate_dag_invariants`; every `clone()` read deep-copies; no `hash()` of strings; paired-seed statistics and diversity metrics match their docstrings; LC-02 held-out forgetting is measured against the model's own pre-edit field.

## Summary

### Counts by section (investigator-assigned severity, confirmed defects only)

| Section | Scope | CRITICAL | HIGH | MEDIUM | LOW |
|---|---|---|---|---|---|
| A | LLM phase scripts, config wiring | 0 | 5 | 6 | 3 |
| B | Visual diagnostics, app, packaging, tests | 0 | 2 | 5 | 5 |
| C | Visual scripts and root reports | 0 | 5 | 8 | 1 |
| D | Visual CPPN and engine | 0 | 1 | 3 | 4 |
| E | LLM observer, teacher, engine | 0 | 0 | 3 | 4 |
| F | Paper 4 plasticity | 0 | 2 | 6 | 5 |
| G | Paper 3 grafting | 1 | 5 | 8 | 2 |
| H | Visual observers, encoders | 0 | 1 | 2 | 2 |
| I | LLM substrates, diagnostics | 0 | 2 | 6 | 9 |

Mixed labels are counted at the higher level (C6 and C7 as MEDIUM-HIGH under MEDIUM, C5 under HIGH as conditional). A12 and A13 are suspicions and are excluded.

### What the findings have in common

Four patterns account for most of the HIGH entries. The first is that published numbers predate the remediation commit `03d568b`: the Paper 3 README tables (G1), the root visual reports (C1) and the tracked Paper 4 diagnostic (F6) were produced by code or data splits that have since changed, and the partial re-runs already in the working tree disagree with them. The two reverify scripts that produced those re-runs mix fresh arms with pre-fix reference arms (C2, C3, G5), so they do not yet establish the post-fix picture either. The second is resume-by-file-existence with no config fingerprint, present in nearly every experiment script (A2, A4, A5, C4, C10, F7, G2), and in two places a stale result is relabeled with the new fingerprint (C4). The third is pass criteria that cannot fail or that measure something other than their name: the Paper 4 c3 overlap (F1), the token-decay parity (F5), the Theorem 1 bound flag (F9), the Phase 3 verdict table (A1), the Gemma-2 H1 rule (G6), the Prop-6 awakening fraction (I4), and dark-matter thresholds below the random-direction null (F3). The fourth is BF16 evaluation at the precision floor of the quantities reported (F2, G7, G8, G10, E3).

Two findings concern the method itself and are independent of bookkeeping. H1 says the visual RFF-BLR observer's epistemic variance loses its novelty signal once the observation count exceeds the feature dimension, measured on synthetic embeddings only. D1 says archive parents take 80 to 96 percent of core breeding slots on branch generations under the default species sharing. D2 and E2 report the same frontier-freeze mechanism in both engines, with D2 confirmed on a shipped checkpoint.

### Spot-checks performed after the investigators returned

These were checked by reading the cited code in the main session; none of the investigators' numerical reproductions was re-executed.

| Finding | Check | Result |
|---|---|---|
| F1 | `p4_runner_core.py:3407-3429` and `:3973` | Code matches: `x_clean` keeps one input block, `any_clean` is all ones, and `h4_c3` reads `clean_w2_support_overlap`. The mask-only reproduction was not re-run. |
| F9 | `dark_matter_audit.py:183-195` | Confirmed. Operator norm ≤ Frobenius norm ≤ sqrt(m_i m_j) max-entry holds for every matrix, so `bound_ok` cannot become False except by rounding. |
| D1 | `neat.py:454-462`, `branching_archive.py:1087-1116` | Code matches: species sizes are counted over the breeding pool and each injected parent receives a unique negative `species_id`. The 0.81 to 0.96 shares were not re-run. |
| G6 | `run_p3_suite_a_gemma2.py:2777-2803` | Confirmed, with one addition to the investigator's description: the rule also requires UFR to win on all seeds and have positive mean lift. Given those, a control with non-positive mean lift satisfies the clause. |
| A3 | grep of `run_phase3_sae_eot_ablation.py` | Confirmed. `lam_epi`/`lam_prag` are literals in every regime branch at `:1734-1744`. |
| B2 | `logger.py:176-214` | Code matches: `load_metrics` breaks at the first malformed line and `truncate_from_gen` rewrites only when `removed > 0`. |
| G1, C1 | `git log` on the README and root reports | Confirmed. `GRAFTING_README.md` was last committed in `fa6ee1d` (2026-12-08 00:40) and `ABLATION_REPORT.md` in `fff8329` (2026-12-04); `03d568b` is dated 2026-12-08 15:21. |

### Not covered

No finding has been through a skeptic/defender pass. The pytest suite and every experiment script were left unrun, and nothing was executed on a GPU or against a real LLM, SAE or vision checkpoint, so every precision claim (E3, G8, G10) rests on synthetic tensors. Files the investigators did not read in depth: six root scripts (`run_object_ufr_showdown.py`, `run_sanity_checks.py`, `run_phase5_experiments.py`, `analyze_branching_500.py`, `render_gallery.py`, `run_branching_efe.py`); `lexicon.py`, `algo_symbol_circuit.py`, most of `stitch_macros.py` and `realizer.py`; `run_p4_all_gemma{2,3}.py`; `run_p3_phase0_sanity.py`; `atom_curator.py` beyond scoring; the LLM test files beyond the regression suites; the Colab notebook; and the Paper 4 registered plan, against which F8 should be read. One investigator exceeded its compute cap once (see the process note in section H).

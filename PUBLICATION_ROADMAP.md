# What remains before the three Picbreeder papers are publishable

Status on 2026-12-27. The status columns were compared with `outputs/INDEX.md` (state of 24 December, supplemented on 25 December), `docs/rerun-manifest_2026-12-09.md`, `docs/supplementary-measurements_2026-12-24.md`, `docs/audit-remaining_2026-12-27.md`, the status table in `docs/hypotheses_2026-12-21_protocols.md` and the git history since 22 December.

- **Paths.** Folders are named as in the index: Paper 1 folders lie under `outputs/paper1/`, the others under `llm_efe_picbreeder/outputs/paper2/`, `paper3/` and `paper4/`. Configs named without a folder lie in `llm_efe_picbreeder/configs/`.
- **What "run" means here.** The index or a dated document lists the run as finished. The result folders and the manuscripts are not in this repository, so neither the files nor the present wording of the papers was checked. Outcomes are given only where a file in the repository records them.
- **Records.** The sections "Status update" of 15, 17, 21 and 22 December are kept as they were written. Where they differ from the tables, the tables hold. The designs and decision rules of the eleven protocols are in `docs/hypotheses_2026-12-21.md` and its protocol file; the sentence "No experiment has been run" in the first of these is out of date.
- **What is left.** The last section lists, for each paper, what still blocks submission.

## Overall decision

There are three papers. Papers 3 and 4 were merged into one draft (`manuscripts/sae_span_grafting`), and the two originals carry a notice that they are superseded and should not be cited.

| Paper | Title | What it shows now |
|---|---|---|
| 1 | Picbreeder Without People: Open-Ended Visual Evolution with a Closed-Form Novelty Selector | The selector beats neural ensembles and pixel surprisal and has no advantage over nearest-neighbor novelty. Gains in objectness and refinement exist only on the search's own encoder. The proxies for factored representations do not separate the three released Picbreeder networks from rewirings of their own parts, in a test with little power, and rewirings beat their trained twins in the published forgetting test too. The comparison therefore says nothing about selection in either direction |
| 2 | LLM Latent-Space Picbreeder: Open-Ended Search Against the Concept Features of a Frozen Language Model | Four of five registered hypotheses are refuted. H4 is refuted on two teachers by its own clauses and on all three by the plan's table of milestones, which the paper scores since 2026-12-22. The difference in distinct internal maps holds on every teacher and is shared by random sparse graphs in Paper 1 |
| 3 | What Sparse-Autoencoder Span Confinement Buys in Continual Editing of Frozen Language Models | Eight of ten registered hypotheses are refuted. Most protection of earlier skills comes from routing and separate storage. One comparison favors confinement: after equal numbers of training steps a span of 64 atoms changes untouched skills about five times less than an unconfined edit behind the same router. The unconfined edit was trained to a much lower loss in those steps, so the comparison at equal gain decides what the result is worth. That comparison has since been run (protocol 3, `p4_equal_gain`), and the text of protocol 11 records that confinement does not protect at equal gain |

The third column was written on 22 December, before the results of protocols 1 to 4, 6, 8 and 11 and of the corrected runs of 23 to 25 December. Apart from the last sentence on Paper 3 it has not been revised, and the author should check it against the present manuscripts.

No result of any paper shows that novelty-driven search produces networks that are better organized or that forget less, and no paper should be framed around that thesis.

## The eleven protocols

Runs and dates are those of the status table in `docs/hypotheses_2026-12-21_protocols.md`; the folders are also in the results index, except for the protocols that were not run.

| Protocol | Paper | Status | Folder or missing piece |
|---|---|---|---|
| 1. Held-out critic on human-bred pictures | 1 | Run 22 December | `forced_choice_10seed`, `uniform_random_barred_10seed` |
| 2. Score ablation with copies barred | 1 | Run 22 December | `phase10_ablation_10seed_barred`, `phase10_ablation_10seed_barred_analysis` |
| 3. Span of 64 atoms at equal gain | Merged | Run 22 December, two seeds per model as designed | `p4_equal_gain` |
| 4. Rewired random graphs in Track 1 | 2 | Run 22 December | `phase1_track1_random_graphs` |
| 5. Random directions in place of SAE atoms | Merged | Not run. It was to run only if protocol 3 supported confinement or left it undecided. The text of protocol 11 says that confinement does not protect at equal gain, so the condition appears not to be met | Author to confirm that it is dropped |
| 6. What selection adds to the mutator | 2 | Run 22 to 23 December | `phase3b_selection_null` |
| 7. Static steering that is not told the skill | Merged | Started 27 December (about 22:20 UTC) on the author's computer; no result seen | `eval_suite_a_fp32.py`, not committed: local branch `feat/merged-paper-labelfree-radius` |
| 8. Human-bred networks against rewirings and growths | 1 | Run 23 December | `human_bred_control`, `human_bred_extras`, `cyclic_forgetting_human_bred` |
| 9. Blind rating of the archived texts | 2 | Not run | `build_text_rating.py` is not written; three raters. The archives that it needs come from protocol 6 |
| 10. Blind naming of the evolved pictures | 1 | Not run; scripts written | `scripts/build_naming_study.py` (commit 346e530); five raters |
| 11. Edits stopped on validation data | Merged | Run 23 December | `p4_stopped_stream` |

## Paper 1: Picbreeder Without People

Target: a GECCO or ALIFE full paper, Artificial Life (journal), or an open-endedness workshop at NeurIPS or ICLR.

### Experiments

| # | Experiment | Why | Cost | Status |
|---|---|---|---|---|
| 1.1 | Retrain the selector-UFR dense twins (`run_selector_ablated_ufr.py --no-sparse`, new output folder) | The selector table's twin columns use the old structural-position count (audit D1) and the raw symmetry that includes dead units (D5); its caption carries a caveat | About 20 h | Done (2026-12-16): `selector_ablated_ufr_dense_v2` (commit c748737); Paper 1 Table tab:selector updated (Vault PR #282). The same audit with fine-tuning at 1e-4 has not been run (`configs/reruns/selector_ablated_ufr_lr1e-4.yaml`, and `selector_ablated_ufr_lr1e-4_one_parent.yaml` with a matched random arm; about 18 h) |
| 1.2 | Held-out critic or a small human rating of the cascading and burst results | Every detail-utility comparison scores the objective the bursts optimize. Recognizability in the figures is the authors' judgment. The held-out critic is implemented but was never run | Critic: hours. Human rating: organize, e.g. 3 to 5 raters, 100 to 200 image pairs | Held-out critic: done for cascading (`phase12_cascading_10seed_heldout`), isolated bursts (`phase11_exaptation_heldout`, `phase11_exaptation_heldout_b32`) and the score ablation (`phase10_ablation_10seed_barred_analysis`); the critic itself was tested in protocol 1 (`forced_choice_10seed`). Human rating: not done, author decision. Protocol 10 would cover it only in part, because it compares cascading niche leaders with human-bred pictures and rates neither the bursts nor cascading against flat branching |
| 1.3 | A redesigned factorial that separates open-ended selection from NEAT's incremental growth | The pre-registered factorial could not run, because no cell fit its targets at 30 dB. Without it, the UFR result cannot be attributed to selection | Design work first. Use a criterion that does not need gradient descent to reproduce the image, e.g. NEAT under novelty vs random vs fixed-goal selection with matched growth, scored on the evolved networks only. Then tens of hours | Done (2026-12-16): registered ten-seed run and analysis (PR #43, `selection_growth_factorial`); no hypothesis holds; twins of the random networks added (PR #44); Paper 1 reframed (Vault PRs #283, #290). Three later runs are listed as finished: HSV, fine-tuning at 1e-4 and one-parent drift (`selection_growth_factorial_hsv`, `_rgb_lr1e-4`, `_rgb_one_parent`, commit 108c253). `factorial_forgetting_repeated` (06088b6) repeats the fine-tuning |
| 1.4 | More admissible genomes for the twin comparison | Only 4 of 10 heroes have twins at parity, so the exact sign-flip floor is 0.125 | Audit several winners per seed (`--genomes-per-seed`) on existing runs: hours, no new evolution | Done. For heroes superseded: all ten are reported without a fit limit since 2026-12-21. Five random networks per seed were finished on 2026-12-17 (`rconstruct_twins`, commit 30636ed; outcome in `docs/prereg-selection-vs-growth-factorial_2026-12-15.md`, "Five networks per seed"). The comparison over fit limits is in `twin_fit`; the audit asks for one more pass of `analyze_twin_fit.py` (about 0.1 h) |
| 1.5 | Rerun the semantic-emergence step with float64 KoLeo | Four semantic-table entries are float32 values from encodings that were not stored | About 1.4 h for ten seeds | Done (2026-12-15): float64 values in Paper 1 (Vault PR #280); `semantic_emergence_10seed_f64`, whose commit is not stored |
| 1.6 | Four-pass memory test at the corrected memory speed | Listed as not recorded in the manuscript's limitations | Minutes | Done (2026-12-15): author completed four-pass Memtest86+ clean (zero errors) at default memory speed; recorded in `docs/cpu-nondeterminism_2026-12-09.md` |

### Hypotheses to test with existing data

- **Fit difficulty and reuse (Done; not supported).** The pre-registered H4 hypothesis that genomes harder for gradient descent to fit reuse features more is not supported on the existing ten-seed twins: the correlation has the opposite sign to the prediction for the novel-map fraction but is not significant at n = 10 (rerun check: rho = +0.445, p = 0.20), and the raw novel-map count gives rho = -0.21 (p = 0.56), the predicted sign but also not significant. The fit gap tracks network size (below), which confounds a fraction-based measure. Primary 10-seed heroes (`layerized_sgd`, n=10): Spearman rho = +0.4451, p_less = 0.9051, p_two = 0.1966 (opposite to the predicted negative sign). With 3 object genomes included (n=13): rho = +0.5124, p_less = 0.9631, p_two = 0.0757. Secondary sparse `sgd_twin` (n=10): rho = +0.3232, p_less = 0.8247. ReLU twins (`relu_mlp`, `w2`, `w4`): rho = +0.177 to +0.512. Exploratory: fit gap tracks smaller `total_hidden_neurons` (rho = -0.9025, p = 0.0008 dense; rho = -0.8842, p = 0.0014 sparse) and higher `pca_active_hidden_sym_energy` (rho = +0.7697, p = 0.0134).
- **Selector specificity (Done).** RND-selected genomes show the signature at least as clearly as RFF-BLR genomes; the factorial finds no difference between RFF-BLR selection and drift at matched size (S1 fails), and random sparse DAGs reach the same levels.

### Manuscript

- **Related work.** Done (Vault PR #279): Sheppard et al. engaged, literature sweep added.
- **Abstract and framing.** Rewritten on 2026-12-21: the selector is described as nearest-neighbor novelty with a shift penalty in a Bayesian parametrization, and the network section as a result about proxies.
- **Length.** The paper was 39 pages with appendices on 22 December; choosing a venue and fitting its limit remains.
- **Selector table.** Done (Vault PR #282).
- **Memory test.** Done (2026-12-21): the protocol section reports the four-pass test as clean.
- **Controls of 20 and 21 December.** Done (2026-12-21): the comparison of selectors is reported with NEAT's elite copies barred, and the shift-penalty, feature-saturation, offspring-model, positive-control and cyclic-forgetting runs are in the paper. The spacing ratios of 12 and 10, the revisit contrast of 80.5% and the "collapse" without the score are listed as withdrawn.
- **Not repeated with the copies barred.** The search regimes and the cascading runs. The score ablation has been repeated since (`phase10_ablation_10seed_barred`, commit e42caa9), so a sentence in the paper that still lists it as not repeated has to change. `run_branching_efe.py` now has `--bar-elite-copies`; the cascading scripts do not. The corrected branching config `configs/reruns/semantic_branching_efe_corrected.yaml` has not been run.
- **Runs of 22 to 25 December.** The index lists them as finished. Whether their results and the reading rules of `docs/supplementary-measurements_2026-12-24.md` are in the text has to be checked in the vault. Besides those named above they are `uniform_random_barred_one_parent_10seed`, `replay_random_parents.json`, `picbreeder_positive_control_lr1e-4`, `cyclic_forgetting_live_tasks` and `live_unit_recount`.
- **Prepared and not run.** The exact kernel over 1,000 generations, and the offspring selector with single-view noise (about 0.6 h).

## Papers 3 and 4: merge into one negative-results paper on SAE-span adapter grafting

Target: a negative-results or failure-modes workshop ("I Can't Believe It's Not Better", workshops on mechanistic interpretability and model editing), or TMLR as a careful negative result.

### Thesis of the merged draft

An edit confined to eight fixed SAE atoms is selective mainly because it is small. Among edits that learn, most of the protection of earlier skills comes from routing and from storage that is separate for each task. A span of 64 atoms lowers the change on untouched skills further, about fivefold on every seed of both models after equal numbers of steps and without a loss of accuracy. The unconfined edit reached a training loss 22 and 8 times lower in those steps, nine tenths of the change comes from two of the six tasks, the seeds share prompts, atoms and router keys, and a random subspace of that size was not run. A comparison at equal gain was run on 22 December (protocol 3, `p4_equal_gain`), and the text of protocol 11 records that confinement does not protect at equal gain. The fivefold factor therefore describes edits after equal steps and is no protection by confinement as such. Protocol 11 (`p4_stopped_stream`) asked the same of edits stopped on validation data; its outcome is not recorded in this repository. Edits without a span overfit and repeat themselves, and token decay removes the repetition by switching the edit off, which is known from steering vectors and is no finding of this paper.

### Experiments

| # | Experiment | Why | Cost | Status |
|---|---|---|---|---|
| 3.1 | Rerun Suite A with the fixed code (P3-10 modularity rows, P3-12 data-matched pooled No-EoT arm, P3-11 matched-lift bounds) on both models | Q_func, the novel-map counts and the paraphrase-gap comparison in the manuscript carry defects fixed after the rerun. The pooled arm isolates the EoT operator from the amount of data | About 6 h (Gemma-3) and 7 h (Gemma-2), plus one extra evolved arm | Not done; one-seed pilots only. The index lists `p3_suite_a_gemma3_1b_pilot_v4` (bfloat16 evaluation), `p3_suite_a_gemma2_2b_pilot_v4` and `p3_suite_a_gemma2_2b_pilot_v5` (float32), all at commit 8a9c761. The five-seed Suite A results are still those of 11 December, before the fixes. Two configs per model hold the fixes and have not been run: `p3_*_full.yaml` (five seeds) and `p3_*_corrected.yaml` (ten seeds, all later corrections; about 11 h on Gemma-3 and 14 h on Gemma-2 by the estimate in `docs/audit-remaining_2026-12-27.md`). Evaluating the stored grafts in float32 (protocol 7) would replace the KL columns, but not the pooled arm |
| 3.2 | Rerun Suite B with the fixed random-sparse control (P3-15), joint dominance (P3-8) and FP32 validation scoring (P3-14) | The matched-sparsity random-mask comparison is affected by the truncated distillation data | About 10 h per model | Done in part, at five seeds: `p3_suite_b_gemma3_1b_v5` and `p3_suite_b_gemma2_2b_v6` (configs `p3_gemma3_1b_suite_b_v5.yaml`, `p3_gemma2_2b_suite_b_v6.yaml`; commit 108c253). Covered: the random-sparse control (P3-15, now also matched in trainable parameters) in B1 and B2, float32 evaluation of B1, and forgetting at a matched drop in loss. Not covered: B1 outside the headline dormancy cell; the LoReFT and dense MLP arms of B2, which are kept from the registered run and were selected on bfloat16 validation scores (P3-14); and the strength sweep for joint dominance (P3-8), whose scoring is fixed but which needs `--pareto-sweep`, set neither in the configs nor in the listed commands. Both runs start from the Suite A checkpoints of 11 December. A complete ten-seed Suite B (`p3_*_corrected.yaml`, about 19 h and 27 h) has not been run |
| 3.3 | Lift-matched comparisons as the headline: collateral KL at equal lift across all arms | The defensible version of the "selective edit" question. Partly computed already (static steering costs 0.8 to 6 times the KL at matched lift) | From existing sweeps. Add small-strength sweep points (P3-11) where lifts fall outside the range | Done in part. Suite C: equal gain (`p4_equal_gain`, two seeds per model) and early stopping (`p4_stopped_stream`). Suite B1: forgetting at a matched drop in loss (the two folders of 3.2). Suite A: the wider sweep with float32 evaluation exists for one seed on Gemma-2 only (`p3_suite_a_gemma2_2b_pilot_v5`). By `docs/p3-11-matched-lift-design_2026-12-20.md` the stored Gemma-2 ratios compare two rounding floors, so the range of 0.8 to 6 should not be a headline. Steering without the skill label, with the stored grafts of both models scored in float32 (protocol 7), was started on 27 December; no result yet |
| 4.1 | Regenerate the Paper 4 figures from the rerun summaries | The manuscript's five figures are from the earlier campaign. The rerun's own figures are single-panel bar charts that match none of them | Plotting code only: hours | Done for the registered runs (see below). The figures of the merged draft come from `replot_merged_figures.py` (`manuscript_figures` under Papers 3 and 4) |
| 4.2 | Repeat the seed-42 three-lever diagnostic with the fixed script (P4-4) | The motivating 25.8% to 79.0% numbers come from an earlier run with no rerun counterpart | Under an hour | Done (`p4_plasticity_diag`, one seed; commit not stored) |
| 4.3 | Test whether the token-decay cure holds on more prompts and longer generations | It is the merged paper's main positive finding, and its pass criterion is now 4/5 on Gemma-3 | Hours | Not done. No listed run has more prompts or longer texts: the deployed-gate reruns (`p4_gemma3_1b_deployed_gate`, `p4_gemma2_2b_deployed_gate`) generate 48 new tokens, as the registered runs do. The thesis above no longer counts token decay as a finding, so this item blocks submission only if the author wants to claim it again |

Later runs that no item above asked for, all listed as finished: routed arms trained through the deployed gate (`p4_*_deployed_gate`), the radius control with a gain that follows the radius (`p4_*_radius_control`; on Gemma-2-2B a check failed and its outcome is not read; a repeat at 2, 4 or 8 times the gain was started on 27 December from the same uncommitted branch as protocol 7), the registered runs scored again (`p4_*_rescored`), conditional steering at the gain of Suite A (`p3_cast_gain_gemma2_2b`) and the properties of the model loader (`p3_loader_properties`).

### Completed diagnostics and figures

- **4.1 (Paper 4 figures):** Done. Added `llm_efe_picbreeder/scripts/replot_paper4_figures.py` and its unit test (`llm_efe_picbreeder/tests/test_replot_paper4_figures.py`), regenerated all 5 figures from registered rerun summaries (31 matched arms: accuracy rho = 0.5476, p = 0.00143; forgetting KL rho = 0.7226, p = 4.43e-6), and synced them to the Paper 4 manuscript figures.
- **4.2 (Seed-42 three-lever diagnostic):** Done (`llm_efe_picbreeder/outputs/paper4/p4_plasticity_diag/`, 52.8 min; L13->L25 parity `max|Delta| = 0.000e+00`, `total_overlap = 0`, zero-leak pass). Fixed a post-run `None` formatting crash on `t6_subspace_orth_leak` and a `---` leak-audit hit in `run_p4_plasticity_diag.py`. On clean splits, Lever 1 (`K=8`) stays at 21.9% to 22.9% FinT1 (25.5% to 28.3% CurT1), Lever 2A peaks at `m=64, rho=0.4` (CurT1 39.3%, FinT1 39.2%, Lift +0.860, BWT -0.0003, FgtKL 0.0615), and `m=256` and Lever 3 free-residual arms overfit (FinT1 34.4% to 36.1%, Lift -0.87 to -4.98; 48.6% of L17 `r=4` edit norm lies outside the top-256 SAE atoms).

### Hypotheses for the merged paper

Protocols 3 and 11 have been run, 7 was started on 27 December, and 5 has not been run (table of the eleven protocols). The earlier list is settled: 1) at matched lift the span graft has 1.3 to 6.0 times lower off-topic KL than static steering, below the registered factor of ten; 2) off-span energy does not explain repetition, and decay lowers the effect of the edit together with the repetition; 3) under momentum SGD on Gemma-3-1B the block mask beats the random mask in accuracy on 4/5 seeds and in KL on 3/5, unresolved.

### Manuscript

Done (2026-12-21): the merged draft has one theory section, one protocol section with every departure from the registered plans, and one table of registered hypotheses and outcomes. The comparison with the baselines that the plan had named is in the text; against them one more refutation clause of P4-H1 is met on Gemma-3-1B. Whether the draft has taken up the runs of 22 to 25 December has to be checked in the vault.

## Paper 2: LLM latent Picbreeder

Target: open. The choice was to follow item 2.1, which was not carried out, and the claims that rested on blind ratings have been withdrawn. By the earlier rule this leaves a workshop paper on what holds; the author has to confirm it.

### Experiments

| # | Experiment | Why | Cost | Status |
|---|---|---|---|---|
| 2.1 | Repeat the blind Deepity audits (Phase 3B and 5B top-16, blinded raters) | The "Deepity cure" headline has no rerun evidence; it is currently stated as pending | Rater time; the generation outputs are stored | Not carried out, and no longer needed for a claim, since the claims that rested on ratings are gone. Its successor is protocol 9 (archived texts against corpus sentences), not run: `build_text_rating.py` is not written and three raters are needed |
| 2.2 | Find the cause of the proposition library's unrelated drift (0.112, now losing to LoRA, GCG and direct evolution) | The manuscript reports no cause. It may be a code defect or a real result | Code check first, then a targeted rerun of Phase 3B, about 2.3 h | Diagnosed. Phase 3B was rerun for other reasons: `phase3b_deepity_cure_l8` (language-model arms, commit 8a9c761) and `phase3b_templates_corrected` (template arms, 9400c47), which the manuscript prints. Token swaps were repeated with 20 pools (`token_swap_pools`). Edits from a common starting sentence were started on 27 December (`run_edits_common_start.py`, PRs #67 and #68) and are not in the index |
| 2.3 | Rerun Track 3 (Phase 7) with the U1 and U2 fixes | Arm 1's search used a noise view term, and Q_func used a skewed 256-row sample | About 10 min | Done, and since superseded. `phase7_shared_bridge_u1u2_rerun` (15 December) gave way to `phase7_shared_bridge_learned_edits` (commit 9400c47), which the index names as the printed run. Edits at equal learning: `phase7_shared_bridge_equal_learning` (06088b6) |
| 2.4 | Rerun Phase 2 (L5 margin) and the cross-family audits with the held-out null split (L8 amendment) | Niche counts may be slightly inflated, and the AUROCs carry an in-sample bias of about +0.02 | Phase 2 about 2.4 h; cross-family within Phases 3B, 5B and 6, about 6 h total | Done at five seeds. Phase 2: `phase2_observer_l8`, then `phase2_observer_corrected`, which is printed. Cross-family audits with held-out null passages: `phase3b_deepity_cure_l8`, `phase5b_tier2_and_horizon_l8` and `phase6_track2b_dsl_l8`, the last replaced in print by `phase6_track2b_dsl_full_input`. Transfer scores against the held-out passages: `transfer_heldout_null`. Not run: `phase5b_tier2_and_horizon_reserved_null` (3 to 3.5 h), which sets the null passages aside before the probes are fitted and also corrects the bursts, and the ten-seed presets |
| 2.5 | Decide the Track 1 reporting rule and seed count | The five-seed legacy gates pass, but the ten-seed run fails under the registered gates. Report the registered rule at ten seeds as primary, or justify otherwise | Already run (about 4.2 h at ten seeds) | Decided; the ten-seed run is printed (`phase1_track1_10seed`). The random rewirings of protocol 4 stand beside it (`phase1_track1_random_graphs`). `tier1_gemma3_1b_track1_corrected.yaml` has not been run |
| 2.6 | Rerun or drop the pre-flight table | It is labeled as earlier diagnostics that were not rerun | Minutes | Done (no rerun needed) |

Later runs that no item above asked for. Listed as finished: the corrected comparison of scores (`phase3_sae_eot_corrected`, printed) and its curated arms on their own archives (`phase3_sae_eot_native_archives`), the margin against all printed words (`phase3_delta_comp_printed_words`), random programs with the full budget (`phase6_track2b_dsl_random_full_budget`), sweeps judged by execution (`phase6_track2b_dsl_full_input_sweeps_by_execution`) and rounding of the rotary frequencies (`rotary_rounding`). Prepared and not run: random sentences at an equal number of distinct texts, and the judge that keeps its rubric (`phase2_observer_ablation_judge_whole_prompt.yaml`).

Measurements of 27 December, none of them in the index. PR #67 calls its measurements started, and PR #68 says that its own had not finished; `llm_efe_picbreeder/README.md` says that the Track 3 control was run.

| Measurement | Script or config | Commit |
|---|---|---|
| Continual edits from a common start, and with equal tries | `run_edits_common_start.py` | 1780c68, 4466ddc |
| Track 3 repeated, and with single components removed | `phase7_shared_bridge_learned_edits_repeat.yaml`; `--ablate` with `phase7_shared_bridge_learned_edits.yaml` | 1780c68 |
| Track 3 without the novelty bonus | `phase7_shared_bridge_no_novelty_learned_edits.yaml` | 4466ddc |
| Template null matched on active nodes | `phase3_sae_eot_ablation_null_active_nodes.yaml` | 1780c68 |
| Track 3 edits in sparse networks that were not evolved | `track3_unevolved_sparse.yaml`, `track3_unevolved_sparse_all_connections.yaml` | 32c2b0b |

### Completed checks and decisions

These entries date from 15 December. The numbers under 2.3 belong to a run that the manuscript no longer prints.

- **2.2 (Proposition-library unrelated drift 0.112):** Diagnosed as a benchmark-metric artifact; no Phase 3B rerun is needed. On all 5 seeds, true cross-niche library drift (`lib_u`) and forgetting (`lib_f`) are 0.0000. Commit `03d568b` (`compositional_ufr.py:828-856`) took `torch.maximum(art_diff_abs, lib_diff_abs)`, reducing `0.112` purely to off-diagonal topic shift from replacing fresh unrelated neutral seeds per step (`delta_target = +0.711`, vs. LoRA `+0.045` on 10 diagonal probes, GCG `+0.357` with stalled steps, and Direct `+0.683` with `0.291` forgetting) and creating phantom `prev_edited_forgetting = 0.108`.
- **2.3 (Track 3 rerun with U1 and U2 fixes):** Done (`llm_efe_picbreeder/outputs/paper2/phase7_shared_bridge_u1u2_rerun/`, 498 s, 5 seeds). The verdict dropped from 9/12 to 8/12 (`NO-GO / PARTIAL`): `Q_reach` vs. Direct NEAT flipped to PASS (0.493 vs. 0.263, 5/5), but single-step Adam forgetting flipped to FAIL vs. Dense UFR+X (0.00843 vs. 0.02188, 3/5, p = 0.25) and vs. Dense SGD Twin (0.00843 vs. 0.00834, 3/5, p = 0.9375). Full-corpus `Q_func` narrowed EFE vs. Direct to 0.726 vs. 0.708 (3/5, p = 0.8125), while EFE vs. Dense SGD Twin remains 4.03x (5/5) and novel maps remain 8.94x (5/5). This supports moving Track 3 to limitations or the appendix.
- **2.5 (Track 1 reporting rule and seed count):** Decided. Re-verified with PR #36's L3 directional fix (`score_h4_gates`): 10-seed Gemma-3-1B stays `NO-GO` (`R4_fixed_goal_matches` fires: novel ratio 1.263, Fixed-Goal PCA symmetry 0.2830 vs. EFE 0.3152, p_one = 0.671), Gemma-2-2B stays `PARTIAL`, and 5-seed is `PARTIAL` under registered rules. Report the registered 10-seed gates as primary.
- **2.6 (Pre-flight table):** Done; no rerun is needed. Both Dec 10 registered-rerun summaries already exist (`llm_efe_picbreeder/outputs/shared/phase0_sanity/` and `llm_efe_picbreeder/outputs/shared/phase0_sanity_gemma3_1b/`). Gates 1 to 3 and all Gate 4 numerical parity checks pass; only the `< 0.6 ms` sliced-SAE latency check misses at 1.11 to 1.77 ms at JEDEC memory speed. Update Table A1 directly from those files.

### What survives

Not the three hypotheses that this section listed until 2026-12-21. With the Matryoshka dictionary the search does fill more niches (58.8 against 37.8 of 128, 5/5 seeds), but the 24 starting sentences already fill 11 against 7, the ratio does not grow, and the dictionaries differ in more than nesting. The evolved concepts transfer to two other models, and so do the templates, over which no advantage is found on shared concepts. Track 2B fails its own registered rule. What holds on every teacher is a difference in the number of distinct internal maps, which random sparse graphs share in Paper 1. The two candidates for a finding of its own have been run since: rewirings of the evolved graphs on Paper 2's own teachers (protocol 4, `phase1_track1_random_graphs`) and what selection adds to the mutator (protocol 6, `phase3b_selection_null`). Their outcomes are not recorded in this repository, and they decide what this section can say.

### Manuscript

Done (2026-12-21): every registered refutation clause is scored in one table, the departures from the plan are listed in one section, and the claims that rested on blind ratings are gone. Open since the audit of 27 December: whether the claim of a factor of 4.24 (Gate 1a, finding P2SEARLY-18) is withdrawn. Whether the text and tables match the printed folders of the index has to be checked in the vault.

## Program-level tasks

- **One commit for every reported table.** Run all reruns at one code commit; the orchestrator now records the commit of each step. Not met: the printed folders come from several commits, some with uncommitted changes ("+" in the index, e.g. `knn_clone_control_10seed`) and some with no stored commit (`semantic_emergence_10seed_f64`, `phase5b_tier2_and_horizon_l8`). The author has to accept this and disclose it, or rerun.
- **Order.** Protocols 1 to 4, 6, 8 and 11 have been run. Protocol 7 was started on 27 December. Of the rest, 9 needs a script and raters, 10 raters, and 5 appears to have lost its condition.
- **Seed counts.** Five seeds give an exact sign-flip floor of 0.0625, so nothing is significant at 0.05 with a single test. Where a claim needs significance, use ten seeds; Paper 3 and 4 ten-seed runs need ten-seed Paper 3 Suite A checkpoints first. No ten-seed run of Papers 3 and 4 exists. In Paper 2 only Track 1 has one, and its other ten-seed presets now hold corrected settings, so they would be new campaigns and not replications.
- **Compute.** Concurrent heavy runs need sign-off.
- **Vault rule 0.** The vault keeps the manuscripts only. Wiki ingest of these results needs an explicit request.

## Status update (2026-12-15, evening; superseded by the next section)

- **1.1 (selector twins):** running on 16 threads into `outputs/paper1/selector_ablated_ufr_dense_v2`, on the same genomes as the published table (`--reuse-evolution-across-commits`; the stored commits are recorded in its summary).
- **1.2a (held-out critic):** cascading archives scored with CLIP ViT-B/16 and held-out prompts and views (`scripts/score_cascading_heldout.py`). On the run's own top-8 by `u_detail_eot`, cascading does not beat flat branching under the held-out critic (4/10 seeds, p = 0.58, Holm 0.80) or the matched-injection arm (7/10, p = 0.40). The cascading claim in Paper 1 must be restated accordingly. The burst scorer (`scripts/score_bursts_heldout.py`) is written and queued.
- **1.3 (factorial):** redesigned (`docs/prereg-selection-vs-growth-factorial_2026-12-15.md`), implemented (`scripts/run_selection_growth_factorial.py`) and piloted twice. Pilot 1 found that fixed-topology cells audited generation-0 genomes and that fixed-goal growth stays at about 9 hidden nodes; both are handled by Amendment 2 (latest-generation tie-break, per-genome size-matched random null R-MATCHED). Pilot 2 confirmed the fixes. A registered 10-seed run takes about 3 hours on 4 threads.
- **Selector-table size confound:** in the stored selector runs, uniform-random drift winners have about 57 hidden nodes against 19 to 27 for EFE, so the table's drift comparison is not size matched. The factorial addresses this; the Paper 1 text should say so.
- **1.4 (more genomes per seed):** not started; it needs twin training per extra genome (about 25 minutes each on 16 threads) and a code change to the Kumar script.

## Status update (2026-12-17)

- **Paper 1 science.** Every experiment listed above is done except the human rating. The selection-versus-growth factorial (ten seeds) supports no registered hypothesis; random sparse DAGs at the matched size reach the evolved genomes' levels of feature reuse and symmetry, and their gradient-trained twins show the same novel-map gap as the RFF-BLR genomes' twins (three shared parity seeds) and a larger symmetry gap (8/10, p = 0.014). Under held-out critics (CLIP ViT-B/16 for cascading, ViT-B/32 for isolated bursts) cascading's detail gain and direct search's lead over isolated bursts both disappear; the objectness-margin gain of cascading (Holm p = 0.035) is unaffected because it was never scored by the bursts' critic.
- **Running.** Dense twins for all five random networks per seed (`scripts/run_rconstruct_twins.py --genomes-per-seed 5`, 16 threads, about 8 h) to raise the power of the random-versus-evolved novel-map comparison, which now rests on four and three parity seeds.
- **Remaining for Paper 1.** Venue and length; the memory-test sentences; the human rating (author decision); a cross-manuscript consistency check against Papers 2 to 4, which may still cite the UFR result as evidence for open-ended search.

## Status update (2026-12-21)

- **Review and corrections.** The three papers were corrected section by section against the stored results: about 1,620 numbers were checked in Paper 2, 4,100 in the merged draft and 970 in Paper 1, and 144 remaining errors that the checks found were fixed. No experiment was rerun for the corrections. The vault has the corrected `main.tex`, `references.bib`, `main.pdf` and figures; nothing is committed.
- **Code.** The changed defaults are recorded in the addendum of 2026-12-21 in `docs/stage2-decisions_2026-12-09.md`.
- **Remaining for all three.** The experiments of `docs/hypotheses_2026-12-21.md` (author decision), a venue for each paper, and the length that it allows.

## Status update (2026-12-22)

- **Texts.** A check of the papers against each other and against the plan led to further corrections, all of them installed. The main ones: Paper 1 now reports nine rewired networks under the published forgetting test, which had been run and not mentioned; Paper 2 scores the milestone condition for H4 and describes its reruns correctly; the merged draft states that its 64-atom result was obtained after equal steps and not at equal gain, that the change on untouched skills follows the fit over all arms, and that the tasks and not the seeds are the units of that comparison (a factor of 4.3, 95% interval 1.5 to 12.5, over five tasks). Nine older figures of Paper 1 were redrawn. The numbers added on this day are recomputed by `scripts/recompute_text_numbers_2026_12_22.py`.
- **Code.** The routed LoReFT-style arm and the random-subspace arm of the merged draft, which no run had used, were wrong and are fixed (`docs/stage2-decisions_2026-12-09.md`).
- **Backup.** None of the stored results behind the three papers is under version control (32 GB for Paper 1, 80 MB for the others). They should be backed up before new runs start.
- **Experiments.** The plan is final: ten experiments, about 21 hours of machine time, in `docs/hypotheses_2026-12-21.md`, with one protocol each in `docs/hypotheses_2026-12-21_protocols.md`. The first three (about 7.5 hours) each bear on one open sentence of one paper. None has been run. The scripts for experiments 1, 3 and 4 are `scripts/score_names_forced_choice.py`, `llm_efe_picbreeder/scripts/run_p4_equal_gain.py` with `analyze_p4_equal_gain.py`, and `llm_efe_picbreeder/scripts/run_track1_random_graphs.py`.
- **For the author to confirm.** Whether the go/no-go row of Phase 1 in the plan of Paper 2 ("NO-GO: paper's central weight-space claim refuted") was meant as a condition for refutation. The paper reads it that way.

## What still blocks submission (2026-12-27)

"Blocks" means that a claim or table of the paper depends on it. Runs that would only strengthen a paper are named as optional.

### Paper 1

- **Runs.** None that the documents require. Optional: the selector audit at a fine-tuning rate of 1e-4 (about 18 h) and the search regimes and cascading runs with copies barred, which the paper names as not repeated.
- **Author decisions.** Venue, and with it the length. Whether to hold the naming study (protocol 10: five raters, and first the question of an ethics review) or to submit without a human rating. Permission of the Picbreeder archive's authors before results on its genomes are published (protocol 8); the license text was provisional on 22 December.
- **Writing.** Cut to the venue's limit. Check that the outcomes of protocols 1, 2 and 8 and of the runs of 23 to 25 December are in the text, and that the score ablation is no longer listed as not repeated.

### Paper 2

- **Runs.** Finish and index the measurements of 27 December that the paper is to use; the README says that five of them are not printed. Optional: Phase 5b with a reserved null set (3 to 3.5 h).
- **Author decisions.** What the paper's main finding is after protocols 4 and 6, and then the venue. Whether the texts are rated (protocol 9: script and three raters) or the paper keeps saying that they were not. Whether the claim of a factor of 4.24 goes. Whether the Phase 1 "NO-GO" row of the plan was meant as a condition for refutation.
- **Writing.** Build the paper around the finding that is chosen. Check each table against the printed folders of the index.

### Merged draft (Papers 3 and 4)

- **Runs.** Suite A in float32: its stored five-seed KL values were measured in bfloat16, and the review of 21 December asks for new values before the KL columns are printed. The short way is protocol 7, which evaluates the stored grafts. It was started on 27 December together with the radius control on Gemma-2-2B at a higher gain. Both have to finish, be checked against their reading rules, and be committed and indexed. The long way is item 3.1, which also gives the pooled arm and corrected modularity values.
- **Author decisions.** Short or long way for Suite A; the long way also calls for a new Suite B from the new checkpoints (about 70 h for both models at ten seeds). Whether token decay is claimed at all (item 4.3). Whether protocol 5 is dropped. Whether the measurement of the model loader calls for a run with `experiment.exact_model: true`. Venue and length.
- **Writing.** State the result at equal gain where the abstract, discussion and conclusion speak of the fivefold factor. Say which arms of Suite B2 were kept from the registered run. Take up the radius control, the deployed-gate runs and protocol 11.

### For the author to confirm

1. The folders that the index lists are complete on disk, and the hours given in parentheses in the manifest, which were estimates on 24 December, belong to runs that have finished.
2. Which measurements of 27 December have finished, protocol 7 and the radius control at a higher gain included. That these two were started is known from the log of the working session of that day and from no file in this repository. All finished ones need rows in `outputs/INDEX.md`.
3. The verdict of protocol 3 in the output of `analyze_p4_equal_gain.py`. This file relies on one sentence in protocol 11.
4. Which of the runs since 22 December the manuscripts already report, and their present page counts.
5. Whether the stored results have been backed up. The advice of 22 December has no recorded follow-up.
6. These numbers, kept from earlier versions of this file, for which no source was found in the repository: the correlations under "Fit difficulty and reuse" (Paper 1), the correlations under 4.1, the values of the clean rerun under 4.2, the values under 2.3, and the symmetry values under 2.5 (whose p of 0.671 also differs from the 0.660 in `docs/peer-review_2026-12-21_reviewer-reports.md`). The page count of Paper 1 and the counts of checked numbers in the update of 21 December cannot be traced either.

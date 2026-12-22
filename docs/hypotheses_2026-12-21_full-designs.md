# Full designs of the 27 proposed hypotheses, 2026-12-21

Written by four proposing agents from the corrected papers and the stored results, and kept as they were written. Three critics have since found errors in units of replication, decision rules, costs and some quoted numbers, so these designs should not be run as they stand. The final plan is [hypotheses_2026-12-21.md](hypotheses_2026-12-21.md), and the protocols that replace these designs are in [hypotheses_2026-12-21_protocols.md](hypotheses_2026-12-21_protocols.md).

## Paper 2

### L1. Does selection add anything to sampling? Full score against uniformly random parents, language-model mutator

**Claim.** With the language-model mutator, parents chosen by the full score fill more valid niches in 1,200 evaluations than parents drawn uniformly at random.

**Sentence at stake.** Section 6.3 (main.tex l.771): "Above all, no arm samples the language model without selection, so that the contribution of the evolutionary search to the result is not measured." Also Section 9.1 (l.1122), "What the search adds to mere sampling has not been measured", and the conclusion (l.1140), "the features of such a model can fill an archive of concepts, provided that they are curated, that novelty is rewarded, and that the mutation operator writes fluent text."

**Why it matters.** This is the only positive statement the paper makes about open-ended search, and every comparison behind it is of one searching arm with another. Stored files make a null plausible. Five independent 3,600-evaluation Flat runs fill largely the same niches: 72 of 125 concepts in all five, 16 in none, mean Jaccard overlap 0.83 against 0.56 expected for random sets of that size (discovered_v5_concept_indices in phase5b_tier2_and_horizon_l8/runs). On the template bank, 100 to 108 unselected sentences already hold 12.0 niches, while the search on the same bank holds 7.2 after 48 and 15.4 after 480 evaluations (phase3_sae_eot, phase2_observer_l8).

**Design.** Core, ten seeds (five stored, five new), 24 texts x 50 generations: (a) Flat with the full score; (b) uniform parents, i.e., the same runner, mutator, filter, bank, archive rule and five-view audit, but both score weights zero, no elites, no branching from the archive, no likelihood mask on parents. The archive in (b) only counts. Positive control: the measure already registers known losses at equal budget (bursts -10.6 niches on all five seeds; removing novelty -16.2 on templates). Manipulation check: in (b) the rank correlation between score and being chosen must be near zero. Secondary: niches at equal numbers of valid texts, to separate reach from yield. Second stage, only if (a) leads by 4 or more: (c) uniform draws over occupied niches without a score, and (d) independent single mutations of the start sentences, which split the lead into archive feedback, score and accumulation. Separate full-budget nulls that the paper names as missing: 7,200 random template sentences and 2,176 random programs, filed by the archive rule. Save all archive texts; L3 and L4 use them.

**Primary outcome.** metrics.valid_niches_v5_tight42, (a) minus (b), paired by seed: exact two-sided sign-flip test at ten seeds (floor 0.002), with a 95% paired-t interval and a 90% interval for equivalence. The template and program nulls form a Holm family with it (0.006 reachable for three).

**Prediction.** Flat ahead by about 8 niches. No stored run bears on this directly; the figure is the middle of a bracket from 0 (independent seeds converge on the same niches) to 16.2 (loss when novelty is removed on templates, 39.0 to 22.8). For templates and programs I expect the full-budget nulls to close most of the gaps of 39.0 to 12.0 and 8.8 to 4.8.

**Kill criterion.** Refuted if the 90% interval lies inside +/-5 niches (4% of the 125-concept bank, half of what bursts cost), or if the mean is zero or negative. Confirmed if p <= 0.05 with a positive mean. If the interval excludes zero but the mean is below 5, the paper reports that selection adds a few niches and gives the number.

**Power.** Flat 70, 67, 68, 66, 66 and Cascading 53, 58, 56, 58, 59 (phase3b_deepity_cure_l8/runs) give a paired SD of 4.04. At ten seeds: 95% half-width 2.9, smallest effect detectable with 80% power 4.0, power to declare equivalence within +/-5 at a true difference of zero 0.96 (0.90 at 1, 0.70 at 2). The predicted 8 is twice the detectable effect. Templates: Full minus no-novelty SD 4.76, detectable 4.7. Programs: Flat minus null SD 1.4, detectable 1.4.

**Cost.** Core: 15 runs x 6.4 to 7.0 min (total_wall_time_s 384 to 423 s in phase3b_deepity_cure_l8; 503 to 590 s in the older folder) = 1.7 h, up to 2.4 h at the older speed, plus one rerun of a stored seed to check that the present code reproduces it. Second stage: 20 runs, 2.2 h. Template null: 10 x at most 6.9 min = 1.2 h, plus five fresh Full runs at about 8 min = 0.7 h. Program null: 10 x about 4 min = 0.7 h, plus five fresh Flat runs = 0.35 h.

**Code status.** Arm (b) needs only a new YAML with its own output_dir: scripts/run_phase3b_deepity_cure.py:2899-2943 reads lambda_epi, lambda_prag, branch_inject_count, outer_elitism, strict_nll_parent_mask and nll_gate_block_penalty from the config, and a flat-only run keeps 50 generations (l.2858-2865). I read the selection path: with both weights zero the Gumbel draw is uniform without replacement (src/llm_efe_picbreeder/observer/rff_blr_batch.py:360-382), and the mutator uses parent scores only to rank elites (substrates/track2_llm_mutator/llm_mutator.py:1110-1112), otherwise rng.choice. A named arm is safer than reusing llm_mut_flat_efe (arm_run_spec, l.168). To write: saving all archive texts (audit_run, l.942, keeps 16); arms (c) and (d) as reproduce hooks; a template hook that ignores parents, since run_random_madlibs_null_seed (scripts/run_phase3_sae_eot_ablation.py:1982) draws only as many sentences as the finished archive holds and applies no archive rule. On templates zero weights are not blind, because crossover favors the fitter parent (track2_concept_dag/concept_dag.py:1930). Programs: config key random_null_samples_per_seed, 384 to 2176.

**If confirmed.** The paper gains its one direct finding: at a fixed budget and with the same mutator, selection by features of a frozen model widens the archive, by a stated number of niches. The second stage says whether the score or the archive does the work.

**If refuted.** The archive is a product of the bank and the mutator. Sections 6.3, 9.1 and 9.4 then say that sampling the mutator fills as many concepts, and the condition "that novelty is rewarded" is dropped from the conclusion.

**Confounds.** All seeds start from the same 24 hand-written sentences (llm_mutator.py:83-108), so seeds sample the search only. The mutator's own retry filter acts in both arms. Without the likelihood mask, arm (b) may lose yield and not reach, hence the comparison at equal numbers of valid texts. Do not mix stored folders: Flat at seed 42 gives 65 in the older one and 70 in the rerun.

**Depends on.** Nothing. L3 and L4 reuse its texts.

### L2. Random sparse graphs in Track 1, equal in hidden nodes, connections and trainable parameters

**Claim.** Sparse graphs that were never selected, with the hidden nodes, connections and weight scales of the evolved Cascading networks, have a novel-map fraction within 0.10 of the evolved ones on both language-model teachers.

**Sentence at stake.** Section 9.3 (l.1136): "if random graphs of the same size show the same difference from their twins, as they do in the image setting, then nothing in Track 1 depends on the language model at all." Also Section 5.2 (l.581), "It appears instead to be a property of the sparse evolved graphs themselves; whether evolution is needed at all is not tested here", l.583, "its size was not measured", and l.676.

**Why it matters.** The paper calls this its most important missing control, and it is the condition for joining Track 1 to the companion paper's section on the measure. Because an evolved network costs about 18 s here, it is also the best-powered test of a selection effect on this measure anywhere in the program. The companion study left the question marginal (evolved minus size-matched random -0.123, 8 of 10 seeds, p = 0.023, 0.070 after Holm).

**Design.** Stage A, without twins: Cascading on 40 seeds (the ten registered and 30 fresh) per language-model teacher, genomes saved, two elites per seed. For each elite 20 random graphs of kind R1 (same graph, weights and biases redrawn at that network's own SD; equal layer widths, pass-through units and trainable parameters) and 20 of kind R2 (rewired, same N, E, activations and weight multiset, biases shuffled). Fields with SD below 0.04 are rejected, as in the search, and rejections counted. Also recorded: novel maps per evolved unit without pass-through units, and symmetry energy. Stage B: one R1 and one R2 graph per seed on ten seeds per teacher through the full audit (dense SGD and ReLU twins, equal-adaptation forgetting). Manipulation check: the ten registered seeds must reproduce their stored fractions. Positive control: dense twins lie at 0.94 against 0.19 to 0.23, so the measure separates networks that differ.

**Primary outcome.** Novel-map fraction, evolved minus the mean of its R2 draws, averaged over the two elites, 40 seeds per teacher: two-sided sign-flip test (10^6 random sign vectors) and the 90% paired-t interval against +/-0.10, Holm over two teachers. Stage B: random graph minus its own SGD twin, exact sign-flip at ten seeds (0.002, or 0.004 after Holm).

**Prediction.** Stage B: random graphs show the gap to their twins on 10 of 10 seeds, by -0.3 to -0.7 (companion study: 0.562 against 0.931, 10 of 10). Stage A: evolved lower than random by 0 to 0.12; the upper end is the companion study's -0.123, the lower its result on active units (-0.016, SD 0.096).

**Kill criterion.** Refuted on a teacher if the 90% interval is not inside +/-0.10 and the sign-flip test gives p <= 0.05 after Holm with the evolved networks lower. If random graphs show no gap to their own twins in Stage B, the paper's present reading is wrong as well.

**Power.** outputs/paper2/phase1_track1_10seed/summary.json: evolved fraction 0.229 (SD 0.191) on Gemma-3-1B, 0.190 (SD 0.097) on Gemma-2-2B; evolved minus own twin -0.709 (SD 0.180) and -0.750 (SD 0.131). outputs/paper1/selection_growth_factorial/analysis.json: evolved minus matched random SD 0.139. At 40 seeds and SD 0.20 the detectable difference is 0.091 and the power to show equivalence 0.86 (0.99 at SD 0.14). An effect of the companion study's size (0.123) would be found with power above 0.95. Stage B detects 0.13 to 0.18 at ten seeds against a predicted 0.3 or more.

**Cost.** Evolution 40 seeds x (19.3 + 16.7 s) = 24 min (evolution.wall_time_s, same file); measures on 6,400 small graphs, a few minutes (not timed); Stage B 40 ports x 80 to 83 s = 55 min (teacher wall time less evolution, over 60 ports). Total about 1.4 h. Corpora are cached.

**Code status.** No random arm exists (TRACK1_ARMS, llm_efe_picbreeder/scripts/run_phase1_track1_ufr.py:301) and genomes are not stored, so they must be evolved again. _audit_single_elite (l.130) takes any genome and a concept label and does all of Stage B. R1 exists and fits: create_matched_random_genome (src/efe_picbreeder/diagnostics/weight_space.py:32), called with that network's own weight and bias SD. R2: matched_marginal_random_genome (src/efe_picbreeder/cppn/picbreeder_import.py:335) keeps N, E, activations and weights but sets every bias to zero, and it raises an error when E is too small to cover all nodes (the same construction fails on one of five stored Track 3 routers); bias shuffling and degree-preserving edge swaps as a fallback must be added. RandomSparseMaskControl (grafting/baselines_graft.py:983) is a control for grafts on dictionary latents, with zero biases and its own output initialization, and does not serve here. HiddenMapsPCAReport.num_structural_novel (diagnostics/ufr_suite.py:71, 306) gives the count without pass-through units but is never written out. To write: a driver of about 200 lines.

**If confirmed.** Sections 2, 5.2, 5.4 and 9.2 state as a result that the difference belongs to sparse graphs and not to evolution or to the language model, with the share due to layering measured. Track 1 moves into a joint section on the measure with the companion paper.

**If refuted.** Selection lowers the number of distinct maps beyond what size explains. That is the first evidence of this kind in either paper and gives Track 1 a finding of its own; R1 against R2 says whether weights or wiring carry it.

**Confounds.** About two novel maps per network makes the fraction coarse, hence 40 seeds. Rejecting flat random fields selects on output; the rate is reported. Rewiring changes the number of pass-through units, which R1 and the count without them control. Twins of random graphs may miss the fit rule more often, so both filtered and unfiltered results are given.

**Depends on.** Nothing. L7 reuses the evolved networks. If Track 1 is merged with the companion paper, run this before L1.

### L3. Blind rating: do the archived texts make sense, and do they express the concept of their niche?

**Claim.** More than 15% of the best texts of the language-model arms are judged to make no sense by raters who do not know the arm.

**Sentence at stake.** Section 9.4 (l.1140): "It has not been shown ... that the texts make sense." Also Section 9.3 (l.1134), "Coherence was not rated, so that nothing is known about the sense of the texts", and the registered clause of H2 that more than 15% incoherent texts among the 16 best refutes it.

**Why it matters.** Every count in Tracks 2A and 3 is a count of latents that fire, and the paper calls them concepts. A referee will ask first whether a reader would see the concept. The rating was registered and not carried out (l.756), and it needs no computation.

**Design.** Items from stored files: the 16 best texts x 5 seeds of the Flat and Cascading language-model arms (160 texts) and of the template arm (80); 40 WikiText sentences of the same length as positive control; 40 word-shuffled texts as negative control. Order random, arm hidden. Question 1: does the sentence state something without contradicting itself (yes/no)? Question 2: which of four labels fits, the niche's own or three drawn from other occupied niches (chance 0.25)? At least two raters, one of whom is not the author. A model may be the second rater only if it is instruction-tuned and from another family than Gemma. Valid only if raters pass at least 90% of WikiText and at most 10% of shuffled items on question 1. If L1 has run, add 80 unselected mutator texts.

**Primary outcome.** Share of the 160 language-model texts judged senseless by majority, or by the author where two raters differ, against 0.15: exact binomial test. Secondary: label choice against 0.25, exact sign-flip over concepts (38 distinct in the Flat arm), and Cohen's kappa.

**Prediction.** 25 to 35% senseless. Basis: in my own unblinded reading of the 38 distinct Flat texts, 9 (24%) contradict themselves or say nothing ("200 mph while moving slowly", "large, but very small, cloud") and four more are doubtful. Label choice about 0.4 to 0.5: only 8.7% (Flat) and 15.0% (Cascading) of the texts contain a word from their own label's token list, against 0.7% and 0.6% with labels permuted.

**Kill criterion.** Refuted if 16 or fewer of 160 texts are judged senseless (the exact one-sided test then puts the rate below 0.15). Confirmed at 34 or more. Between 17 and 33 the rate is reported without a verdict. On labels, fewer than 16 of 38 concepts recognized means that the labels do not describe the texts.

**Power.** Exact binomial with n = 160: power 0.88 if the true rate is 0.25 and above 0.99 at 0.30; power to show a rate below 0.15 is above 0.99 if it is 0.05. Labels with 38 concepts: power 0.87 if half are recognized, 0.46 at 40%. Texts and labels are top_elites in phase3b_deepity_cure_l8/runs and phase3_sae_eot/runs.

**Cost.** No computation. 320 items x two questions at 15 to 20 s per item is 1.3 to 1.8 h per rater; this is my estimate, not a measured time.

**Code status.** export_blinded_audit, cohens_kappa and import_blinded_ratings exist (src/llm_efe_picbreeder/diagnostics/stage2_controls.py:538, 637, 683; flags --export-blind-audit and --import-blind-ratings, scripts/run_phase3b_deepity_cure.py:2623-2637). The export has columns for fluency and concept match but no control items and no forced choice, so it does less than the paper needs. With --aggregate-only it works from stored runs but rewrites the summary; use a copied --out-dir. To write: control items and distractor labels, about 80 lines. No usable model rater is cached: gpt2, pythia-160m and the Gemma models are base models, and the one instruction-tuned checkpoint directory is incomplete.

**If confirmed.** The paper states the rate and the registered verdict, and replaces "concepts" by "features" where the label test fails. The claim becomes one about what an SAE score rewards.

**If refuted.** The missing half of the conclusion is supplied: the archives hold sentences that readers accept and, if the label test passes, recognize as instances of the concept.

**Confounds.** Template sentences are recognizable by style, so blindness to arm is weak between generators and good between Flat and Cascading. The top 16 are the best texts, so the rate is a lower bound for the archive. Labels come from the output side of the latent (logit lens of the decoder, teacher/concept_curator.py:405-431), texts are filed by its input activation; a failed label test can mean a bad label and not a bad text. Add input-side labels from the reference corpus as a second label set.

**Depends on.** The author's approval of the second rater: a model rater means a download or sending the texts to an outside service.

### L4. Is the Matryoshka dictionary's lead a result of the search or of the bank?

**Claim.** The Matryoshka bank's lead in niches over the JumpReLU bank is already present, at 1.25 times or more, on English sentences that no search has selected.

**Sentence at stake.** Section 8 (l.1066): "With the Matryoshka dictionary the search fills 58.8 of 128 niches, against 37.8 with the JumpReLU dictionary ... This is the one result of evolution that the experiment supports." Also Section 9.3 (l.1134): "every result is conditional on one corpus, one layer per teacher, and one or two dictionaries."

**Why it matters.** The paper calls this its one result of evolution on that track. Stored curves contradict that reading: the same 24 hand-written start sentences fill 11 niches under one bank and 7 under the other on every seed (ratio 1.57), and the ratio stays between 1.31 and 1.57 through all 24 generations and ends at 1.56. If text that nobody selected shows it too, the sentence is wrong as written.

**Design.** Ten disjoint draws of 960 WikiText sentences (length-matched, not used in curation) and ten draws of 960 single mutations of the start sentences, each filed under both banks with the same likelihood filter, archive rule and five-view audit. Both banks have 128 concepts and the dictionaries similar average L0 (40 and 38). Positive control: the 24 start sentences must again give 11 and 7. Second part, carry-over: the stored 80 best texts of each arm are filed under the other bank, and the archive texts saved in L1 under banks curated at layers 13 and 22 of Gemma-3-1B, to see whether differences between arms survive on a dictionary that the selection never saw.

**Primary outcome.** Log ratio of valid niches, Matryoshka over JumpReLU, on the WikiText draws: exact two-sided sign-flip test against ln 1.25 over ten draws, with a 95% interval.

**Prediction.** Ratio 1.3 to 1.6, from the start-sentence ratio of 1.57 and the stable ratio over generations.

**Kill criterion.** Refuted if the 95% interval of the ratio lies below 1.25, i.e., if less than half of the final lead (on the log scale) is present without search.

**Power.** phase5b_tier2_and_horizon_l8/runs: 56, 59, 54, 61, 64 against 39, 44, 30, 37, 39 niches; the log ratio has mean 0.448 and SD 0.118, the difference mean 21.0 and SD 4.64. With ten draws the detectable departure from ln 1.25 is 0.117, against a predicted 0.22 at a ratio of 1.56.

**Cost.** No search runs. A full 960-evaluation run, search and mutation included, takes 207 to 234 s (total_wall_time_s, same files), so scoring 960 texts with five views takes at most about 5 min per bank: 2 banks x 10 draws x 5 min = 1.7 h for WikiText, half of that if both dictionaries read one forward pass. The mutated texts double it. Curation at two new layers has not been timed.

**Code status.** UniformPhase5BAuditor.score_texts (scripts/run_phase5b_tier2_and_horizon.py:1094) scores any list of texts under one bank with five views; both banks load from runs/gemma2_2b_shared_prep.pt through load_or_build_gemma2_2b_prep (l.1634); the archive rule is SymmetricConceptArchive.insert (engine/branching_archive.py). To write: a driver of about 100 lines. Dictionaries for layers 13 and 22 of Gemma-3-1B, and a JumpReLU dictionary of L0 71 on Gemma-2-2B, are in the local cache, but no script uses the two layers; whitening and curate_concept_bank must be run there.

**If confirmed.** Section 8 becomes a statement about dictionaries: a Matryoshka bank offers more reachable niches to any English text, and search keeps the ratio. The word "evolution" leaves the sentence. The carry-over part tells readers whether comparisons between arms depend on the dictionary used for selection.

**If refuted.** The lead arises under selection. That is a finding, and it justifies the next control, a 32k dictionary without nesting.

**Confounds.** Width, activation rule and bank content differ between the dictionaries, so the experiment locates the lead and does not explain it. The banks were calibrated on WikiText, which may favor both on that corpus; the mutated texts guard against this.

**Depends on.** The primary part on nothing. The layer part on the texts saved in L1.

### L5. Track 3: interference at equal adaptation over three successive edits, with random sparse networks

**Claim.** When each of three successive edits is stopped at the same share of its error removed, the evolved router still changes the five untouched outputs less than its dense SGD twin.

**Sentence at stake.** Section 7 (l.978): "Forgetting at equal adaptation was not measured in Track 3, and hence no advantage in forgetting follows from Table [shared_bridge_edits]." Also Section 9.2 (l.1130): "Hence no advantage in forgetting is claimed in this paper."

**Why it matters.** It is the last place where an advantage in forgetting could survive. At fixed steps the router changes the untouched outputs by 4.1e-3 against 72.6e-3 and is lower on all five seeds, but it also leaves 24.3% of the edit error against 3.7%. In Track 1 the same kind of lead vanished at equal adaptation.

**Design.** Twenty seeds: five stored, 15 fresh with eight concepts drawn from the cached bank of targets. Networks: evolved router, objective-only network, dense port, dense SGD twin, LoRA twin, and a new arm of random sparse networks (the router's graph under degree-preserving edge swaps, equal trainable parameters, trained to the router's outputs). Six learning rates x 240 steps per edit, Adam; each edit is stopped at 50% (primary) or 75% of its error removed, and the lowest interference over learning rates is taken, as in Track 1. Manipulation check: at the registered fixed steps the stored ratio must return. Validity: a network that misses the level on any edit is reported and not imputed. The random arm says whether evolution deserves any credit.

**Primary outcome.** log10 of the change of the five untouched outputs, SGD twin over router, floor 1e-6, at 50% removal: exact two-sided sign-flip test over 20 seeds with a 95% interval.

**Prediction.** The lead shrinks from 2.5 decades to between 0.3 and 1, carried by seeds in which the edited outputs share no hidden unit with the others (interference exactly zero at seed 137). Random sparse networks do as well as the router: on the stored genomes the router's output pairs share a hidden unit as often as after degree-preserving swaps (0.71, 0.04, 0.18, 0.36, 0.21 against 0.63, 0.07, 0.15, 0.50, 0.21; mean difference -0.013, SD 0.085, p = 0.81).

**Kill criterion.** Refuted if the 95% interval includes zero and excludes 2.47, the stored fixed-step mean. If the lead holds but the random sparse networks lie within one decade of the router, it is credited to sparsity and not to evolution.

**Power.** phase7_shared_bridge_u1u2_rerun/runs/seed*.json: router 1.2e-5, 0, 1.3e-2, 7e-5, 7.1e-3; SGD twin 2.1e-1, 3.0e-2, 8.4e-2, 2.6e-2, 1.3e-2; log10 ratio mean 2.47, SD 1.93 (p = 0.0625). At 20 seeds the 95% half-width is 0.90 and the detectable effect 1.3 decades; ten seeds would detect only 1.9. A lead near the low end of the prediction would be reported as not shown.

**Cost.** Stored runs take 85 to 121 s per seed, of which 49 to 57 s is evolution. The sweep adds about 26,000 training steps per seed; at the roughly 3 ms per step of the Track 1 sweep this is 1.5 to 2.5 min. So 20 seeds x 3 to 5 min = 1 to 1.7 h. The sweep has never been run here, so time one seed first.

**Code status.** run_shared_bridge_adaptation_sweep (substrates/track3_shared_bridge/shared_concept_router.py:2746), behind audit.matched_adaptation.enabled in configs/phase7_shared_bridge.yaml, covers only the single edit, where router and twin do not differ even at fixed steps (8.4e-3 against 8.3e-3). It does not answer the question. The three-edit protocol is _run_compat_seq3_edit (l.2364) with a fixed step count; a version that stops each edit at a target share must be written (about 120 lines). _train_multioutput_parity_model (l.1588) accepts any module factory and can train the random networks as DifferentiableDAG. Genomes are stored. Fresh seeds need a small change in build_seed_bridge_dataset (l.483), which reads each seed's Cascading text run.

**If confirmed.** The paper may claim lower interference in shared weights at equal learning, a result of its own, credited to sparsity or to evolution according to the random arm.

**If refuted.** The caution in Section 7 becomes a result: in all tracks the lead in forgetting is a lead in learning less, which agrees with the low-rank adapter literature the paper cites.

**Confounds.** Each network's edit target depends on its own output (for the objective-only network, 0.78 f + 0.19), so edit sizes differ; report interference divided by the initial edit error as well. Twins met the fit rule on only three of five seeds. Exact zeros make the log scale depend on the floor, so a rank version is reported too. A random sparse network may not fit the router's outputs; its fit is reported.

**Depends on.** Nothing.

### L6. Observer controls: raw activations with their own bandwidths, and refitting with a recomputed precision matrix

**Claim.** The raw observer's lead of 19 niches over frozen whitening comes from its wide kernel: with bandwidths fitted to raw distances the lead falls below 10 niches.

**Sentence at stake.** Section 6.1 (l.693): the raw observer uses bandwidths calibrated in the whitened space "and is to that extent handicapped; an arm with bandwidths fitted to raw distances was not run"; (l.718): "H1 is refuted ... The raw observer also fills more niches, by 19.2." Second contrast: Section 3.1 (l.267), "An arm that recomputes Lambda_t at each refit was not run."

**Why it matters.** Whitening is the paper's main methodological proposal, and the arm without it did better on every seed. Either the comparison was between kernel widths, or whitening costs breadth. Raw activations have a mean cosine of 0.99 on held-out text (PHASE0_SANITY_REPORT.md), i.e., a typical distance near 0.14, so bandwidths of 0.41, 0.85 and 1.45 are three to ten times too wide.

**Design.** Templates, 150 generations x 48 texts, ten seeds, everything but the observer equal. Arms: frozen whitening (five stored, five new); raw with bandwidths at the same quantiles of raw distances (ten new); online refit with stale precision (five stored, five new); online refit with the precision recomputed from the stored winners after each refit (ten new). Positive controls: the stored raw arm (+19.2 niches) shows that the count responds to the observer, and the stale arm (revisit rate 0.042 against 0.011) that the revisit rate does. Check: after recomputation the precision must equal a batch computation on the stored winners.

**Primary outcome.** Valid niches, raw with own bandwidths minus frozen: exact two-sided sign-flip test at ten seeds, with a 95% paired-t interval. Second in a Holm family of two: lag-10 revisit rate, recomputed minus frozen.

**Prediction.** The lead falls to 0 to 8 niches; this is an argument from kernel width, and no stored run supports a size. Recomputation brings the revisit rate from 0.042 to within 0.015 of the frozen 0.011.

**Kill criterion.** Refuted if the lead stays at 10 niches or more with p <= 0.05: whitening itself then costs niches. For the second contrast: a recomputed rate more than 0.015 above the frozen one means that refitting, and not staleness, raises revisits.

**Power.** phase2_observer_l8/runs: niches frozen 39, 37, 40, 49, 35; raw 56, 66, 54, 61, 59; paired SD 7.12, detectable 7.1 at ten seeds, 95% half-width 5.1, so means of 3 and 19 are told apart. Revisit rate: frozen minus online mean -0.031, SD 0.015, detectable 0.015. On niches the online arm cannot be judged (SD 14.9 against a difference of 1.8).

**Cost.** wall_time_s in the same files: frozen 413 s, online 418 s, raw 322 s. New runs: 5 x 6.9 + 10 x 5.4 + 5 x 7.0 + 10 x 7.0 min = 3.2 h. The raw contrast alone is 1.5 h.

**Code status.** RawUnwhitenedRffObserver takes lengthscales (observer/baselines.py:325-354), but build_observer_for_regime passes the whitened quantiles (scripts/run_phase2_observer_ablation.py:898-909): computing raw quantiles and one new regime name suffice. OnlineWhitenedRffObserver.force_refit (baselines.py, class at l.606) deliberately leaves the precision alone. It stores only the mean of the two views of each winner and no noise terms, whereas its updates use features averaged over views, so exact recomputation needs per-view residuals and noise terms to be stored as well. At most 1,800 winners arise per run, below the cap of 4,096. About 60 lines.

**If confirmed.** The refutation of H1 is reported as a comparison of kernel widths, and the discussion of the "observer that worked in the cone" is corrected.

**If refuted.** The paper has a result against its own proposal that holds at ten seeds: whitening the activations of a language model narrows the archive.

**Confounds.** The likelihood filter and pragmatic term act in all arms. A lead in niches may come from weaker novelty pressure and not from better novelty; uniform parents on templates (L1) would give the floor.

**Depends on.** Nothing. Rank it below L1: if random parents do as well as the score, the choice of observer matters less.

### L7. Do networks evolved toward a fixed goal forget less, or were their edits smaller?

**Claim.** Once interference is divided by the initial error of the edit, Fixed-Goal and Cascading networks differ by less than a factor of 1.5 at 50% of the error removed.

**Sentence at stake.** Section 5.3 (l.659): "The Fixed-Goal networks, if anything, forget less than the Cascading ones at equal adaptation", and Section 9.2 (l.1130), "the networks evolved toward a fixed goal, if anything, forget less than those selected for novelty."

**Why it matters.** The paper repeats this observation in its discussion, and it runs against the idea behind the whole program. The comparison has a flaw that the comparison with twins does not have: the edit target is 0.85 f + 0.14 with f the network's own output, so the squared edit is about 0.02 where a network outputs 0 and 0.0001 where it outputs 1. Interference is reported in absolute units.

**Design.** The 40 Cascading seeds of L2 plus 40 Fixed-Goal runs with the same seeds, both language-model teachers, two networks per seed, no twins. The compatible edit with Adam over the registered grid of learning rates and steps, on the sparse network only. Reported: raw interference, initial edit error, and their ratio. Manipulation check: if edit errors do not differ between arms, normalization cannot be the explanation and the raw comparison stands. A variant with one common target offset for all networks is run as a second check.

**Primary outcome.** ln of (interference / initial edit error), Fixed-Goal over Cascading, at 50% removal, by seed: two-sided sign-flip test, 95% interval, and a 90% interval against +/- ln 1.5; Holm over two teachers.

**Prediction.** The raw ratio of about 0.58 returns; the normalized ratio lies between 0.8 and 1.2. The basis is the form of the target only, since edit errors were not stored.

**Kill criterion.** Refuted if the normalized 95% interval excludes 1 with a ratio of 0.67 or less. Supported if the 90% interval lies inside a factor of 1.5 either way.

**Power.** From the stored curves (stage2_controls.matched_adaptation in phase1_track1_10seed/summary.json), ln ratio of seed means at 50%: Gemma-3-1B -0.54, SD 0.65 (8 seeds, p = 0.055); Gemma-2-2B -0.54, SD 0.73 (6 seeds, p = 0.16). With 40 seeds, of which about 34 reach the level, the detectable ln ratio is 0.32 (ratio 0.73) and the power to show equivalence within a factor of 1.5 is 0.95. The raw effect is well above that.

**Cost.** Fixed-Goal evolution 40 x (7.8 + 6.7 s) = 10 min; sweep about 5 s per network (the stored sweep costs 59 to 68 s per port for four conditions and at least three networks) x 320 networks = 27 min. About 0.6 h on top of L2.

**Code status.** run_track1_adaptation_sweep (diagnostics/ufr_suite.py:1058) runs the grid but expects both twins; a call for the sparse network alone must be split out. The initial edit error is in its points and is dropped when the summary is written (scripts/run_phase1_track1_ufr.py:471-475). Target at ufr_suite.py:769, absolute interference at l.1045. interference_at_adaptation is in diagnostics/stage2_controls.py:262. About 60 lines.

**If confirmed.** Both sentences are deleted or replaced by the explanation, and the discussion loses a misleading contrast.

**If refuted.** Selection toward a goal gives networks that forget less than selection for novelty at equal learning and equal edit size: a finding on objectives that the paper does not have now.

**Confounds.** Fixed-Goal networks may be smaller; report hidden nodes and connections, and compare within size strata. Seeds that miss the level drop out, possibly more in one arm (four of ten at the highest level on Gemma-2-2B).

**Depends on.** The saved Cascading networks of L2. Not worth a separate run.

### Judged not worth testing

- {"idea": "H3 (bursts) at the registered budget of 17,760 evaluations", "why": "A 3,600-evaluation run takes 8.8 to 9.6 min, so two arms at ten seeds would take about 15 h, and the outcome is already visible. The top-8 margin is 0.936 against 0.935 on a quantity bounded by one. The niche deficit of Cascading is on every seed at both horizons (-10.6, SD 4.0; -12.4, SD 3.8), and it equals the evaluations that the bursts use: after 720 outer evaluations Flat holds as many live niches as Cascading at the end (difference 0.0, SD 3.0, five seeds; 3.0, SD 4.5, at the longer horizon). That sentence can go into the paper from stored files."}
- {"idea": "More seeds or more wrappers for H2, averaging over views", "why": "The difference in false positives is 0.90 points with interval [-2.38, 4.17], and the registered claim needs a halving. The two-view theorem already says why a gain confined to one view is worthless. No affordable number of seeds changes the verdict."}
- {"idea": "Rerunning every phase with the ten-seed presets", "why": "The hypotheses that five seeds refuted are refuted by direction or by size and not by lack of power. The time is better spent on L1 to L5, which add the missing arms. The Track 3 preset cannot run as it stands, because it points to ten-seed text runs that do not exist."}
- {"idea": "Coherence scored by a local language model, by perplexity or by asking a cached base model", "why": "The archive is already filtered by likelihood, so perplexity is circular, and the cached models are base models of the same family or far weaker. Fluent texts that contradict themselves are exactly what such a score passes. Use L3 or leave the limitation in place."}
- {"idea": "The refitted observer judged by its number of niches", "why": "The paired SD against frozen whitening is 14.9 niches for a difference of 1.8, so even 40 seeds would detect only about 7. Only the revisit rate can answer, which is why L6 uses it."}
- {"idea": "The filter x bank x generator factorial (--with-factorial) to explain the rise from 0 to 57-67 niches", "why": "Templates have likelihood scores near 6 nats and never pass the cap of 4.2, so the template cells under the tight filter are empty whatever the bank. The generator is the explanation, and the paper says so."}
- {"idea": "A 32k dictionary without nesting, to credit the Matryoshka lead to nesting", "why": "It needs a download, a new bank and new runs, and it answers a question about dictionaries. It is worth asking only if L4 shows that the lead arises under search."}
- {"idea": "H5 again: a library of separate texts against a LoRA adapter", "why": "Separate strings cannot interfere with one another by construction, so the comparison has one possible outcome. L5 asks the question where weights are shared."}
- {"idea": "Transfer of texts to larger registered models", "why": "It needs downloads and long CPU runs, and only 15 or 16 concepts are shared, with intervals near +/-0.12. The result would not touch any of the conclusions that remain."}
- {"idea": "A random-weight or label-shuffled teacher for Track 1", "why": "It asks whether the language model matters. If random graphs show the same difference (L2), the answer is already no. Reconsider only if L2 is refuted."}
- {"idea": "More weight sweeps in Track 1, for example restricted to existing connections", "why": "The evolved networks score worse than their twins, largely because sweeps leave the valid range, and the companion study found that sweep measures do not separate networks by history. A repaired sweep would still have no claim to test."}

### Corrections to the brief, some of which concern the papers

- Track 1 takes 9.1 min (Gemma-3-1B) and 8.7 min (Gemma-2-2B) per seed for three arms, two networks per arm, all twins and the equal-adaptation sweep, not about 14 min (wall_time_s in phase1_track1_10seed/summary.json: 5,471 and 5,222 s for ten seeds). Evolution is only 8 to 9% of that; an audited network costs 80 to 83 s with the sweep and 15 to 22 s without.
- A mutator run of 1,200 evaluations takes 6.4 to 7.0 min in the rerun folder and 8.4 to 9.8 min in the older one, not about 4 min. The figure of about 4 min fits the 960-evaluation Gemma-2-2B runs (3.5 to 3.9 min). Runs of 3,600 evaluations take 8.8 to 9.6 min (rerun) or 10.4 to 14.2 min (older).
- The Track 3 switch matched_adaptation covers only the single edit, on which router and twin do not differ even at fixed steps (8.4e-3 against 8.3e-3). The three successive edits, which separate them, have no equal-adaptation code. Turning the switch on would not supply the control that the paper names.
- The ten-seed preset for Track 3 points to phase3b_deepity_cure_10seed/runs, which does not exist, and each Track 3 seed reads that seed's Cascading text run to choose its concepts.
- RandomSparseMaskControl(match="trainable") is a control for grafts on dictionary latents and cannot serve as the random arm of Track 1. The usable constructors are create_matched_random_genome (as is) and matched_marginal_random_genome (sets all biases to zero and fails on graphs with few connections).
- Track 1 genomes were not stored, so the random-graph control requires evolving the networks again (about 18 s each). Track 3 genomes are stored.
- Other layers need no download: dictionaries for layers 13, 17 and 22 of Gemma-3-1B and a second JumpReLU dictionary (L0 71) for Gemma-2-2B are in the local cache. No held-out rater is: the cached models are base models, and the one instruction-tuned checkpoint is incomplete.
- Only the 16 best texts per run are stored for Track 2A. Any audit of whole archives under another dictionary, or by raters, needs new runs that save them.
- Paper, Section 3.6 (l.450): "A seed fixes the initial population" is not true of the language-model arms with 24 texts. All seeds start from the same 24 hand-written sentences in a different order (llm_mutator.py:83-108, 1062-1086), and every run has 7 niches at generation 0.
- Paper, Section 8 (l.1066): the Matryoshka lead is present before any search. The same 24 sentences fill 11 and 7 niches on every seed, and the ratio stays between 1.31 and 1.57 over all generations. "The one result of evolution that the experiment supports" is not supported by the stored curves, whatever L4 finds.
- Paper, Sections 7 and 9.2: the router's arrangement is not more separated than chance. On the stored genomes its output pairs share a hidden unit as often as after degree-preserving edge swaps (mean difference -0.013, SD 0.085, five seeds, p = 0.81; script kept outside the repository). The objective-only networks share less than chance on five of five seeds (-0.125, SD 0.152, p = 0.0625). High modularity against the dense twin should therefore be described as a property of sparse graphs.
- Paper, Section 9.1 (l.1126): the cost of bursts in breadth equals the evaluations they consume (difference 0.0 niches, SD 3.0, between Flat at 720 evaluations and Cascading at its end). This is the live two-view count, since the five-view count is not stored by generation.
- Paper, Section 5.3 (l.659): the comparison of Fixed-Goal with Cascading networks uses edits whose size depends on each network's own output, so it is not at equal edit size. The comparison of each network with its own twins does not have this problem.

## Merged draft

### E1. Equal gain: does the 64-atom span protect the base skills, or was the unconfined edit only trained further?

**Claim.** An unconfined rank-4 edit that is stopped, task by task, as soon as its validation lift equals that of the 64-atom span changes the output on T0 less than twice as much as the span does, on both models (at the equal step counts now reported it is 4.8 and 5.3 times).

**Sentence at stake.** Abstract: "One comparison favors confinement: with the router held fixed, a span of 64 directions lowers the change on untouched skills about fivefold on every seed of both models, without a loss of accuracy." Suite C1 section: "The smaller change is not bought here with a smaller gain." Conclusion: "A span of intermediate size does lower the cost further, by about a factor of five, without lowering the gain."

**Why it matters.** The two arms got the same number of steps, not the same amount of learning. Mean training loss over the six tasks starts at 5.13 (Gemma-3-1B) and 4.96 (Gemma-2-2B). It ends at 2.59 and 2.75 for the span but at 0.12 and 0.36 for the unconfined edit (steps[t].train_info in the C1 seed files), which has memorized its 32 prompts and is far past its best held-out value (lift -2.57 and -0.96). Adam moves every write weight by about the learning rate per step, and the unconfined edit has 1,152 or 2,304 of them per read direction instead of 64. Over the 25 runs of the five single-layer arms, the log of the T0 change that a module adds follows the fall of its training loss: r = 0.95 and 0.92 for the module of T5, 0.97 and 0.88 for that of T6. These two modules cause 88 to 97% of the T0 change. The introduction itself accepts a low cost only against an unconfined edit "that has achieved as much". The accuracy clause is already doubtful: the LoReFT-style edit of the same rank, stopped on validation data in Suite B2, reaches 42.0 and 43.6% on the same current-task test items, the span 37.4 and 40.2%.

**Design.** Arms: recruited span m=64 and unconfined edit of rank 4, as registered (same router, T0 anchors, frozen module per task, read rank, Adam at 0.01, cap 1.0, read-matrix seeds, minibatches). Ten seeds: the five registered ones and 2048, 3141, 4096, 5555, 8192. Budget as registered, 35 and 24 steps per task. The task's validation lift (16 prompts, unused in Suite C1 so far) is measured every second step. Equal-gain rule, fixed in advance: for each task the target is the lower of the two arms' best validation lifts, and each arm is read at its first check that reaches it. The six modules so chosen are assembled and evaluated on T0 (128 prompts), T1 to T6 and WikiText-2. Also reported: each arm at its own best validation step and at the registered last step. Positive control: at the last step the factors 4.8 and 5.3 must reappear (at least 3 on nine of ten seeds). Manipulation check: at the chosen step the arms differ by less than 0.2 nats in test lift. Recorded without extra training: relative edit norm on own-task tokens and on the T0 tokens where a module fires; the share of such tokens; KL by base skill; a norm swap (each trained edit evaluated at the other's per-token norm); forced firing (each module switched on for all T0 prompts, so that the result does not rest on two modules and a few misrouted tokens); and 48-token generations of the stopped unconfined edit, to see whether it still repeats itself.

**Primary outcome.** ln of the ratio of KL on T0 (unconfined / span) at equal gain, one value per seed. Exact two-sided sign-flip test against ln 2 over the ten seeds, per model, Holm over the two models, with the 95% paired-t interval.

**Prediction.** Ratio 0.6 to 1.4, i.e., most or all of the factor of five disappears. Basis: on the line that relates T0 change to the fall in training loss through the three span sizes, the rank-4 edit lies at 0.51 and 0.61 times the expected value for the module of T5 and at 1.27 and 1.36 times for that of T6. This is an extrapolation, since the spans never reach its training loss. At each arm's own best validation step I expect the unconfined edit to end 3 to 5 points of accuracy above the span (from the LoReFT-style values, which routing and frozen storage would preserve), at a T0 change that may still be two to three times larger.

**Kill criterion.** Refuted if the 95% interval of the ratio lies above 2 on either model: confinement then protects at equal gain. Confirmed if it lies below 2 on both. The words "no advantage" are allowed only if the interval lies within 1/1.5 to 1.5. Any other outcome is reported as undecided. If the positive control fails, the run is not interpreted.

**Power.** final_forget_kl_t0 in outputs/paper4/p4_gemma3_1b/runs/c1_seed_{42,137,256,512,1024}.json: span 0.186, 0.140, 0.169, 0.137, 0.144; unconfined 0.910, 0.806, 0.579, 0.612, 0.823; SD of the paired log ratio 0.214. Same files of p4_gemma2_2b: 0.129, 0.132, 0.123, 0.121, 0.126 against 0.748, 0.721, 0.605, 0.585, 0.701; SD 0.081. No paired value exists for stopped edits; the forgetting KL of the LoReFT-style edit stopped on validation data in Suite B2 has a log SD of 0.15 over seeds. Planned with 0.35. At ten pairs the exact test has 79% power at a standardized effect of 1.0, i.e., a factor of 1.42 from the margin, and the interval half-width is a factor of 1.28. A true ratio of 1.3 gives power 0.93 at 0.05 and 0.84 at 0.025; a true ratio of 4.8 gives 1.00. Floor 0.002.

**Cost.** 40 runs (2 arms, 10 seeds, 2 models). Measured per arm and seed (summary.wall_time_s in the C1 files, means of five): 2.6 and 2.4 min on Gemma-3-1B, 3.0 and 3.0 min on Gemma-2-2B. With validation passes and two extra evaluations I allow 3.5 and 4.0 min (my estimate): 20 x 3.5 + 20 x 4.0 = 150 min, about 2.5 h plus model loading.

**Code status.** Paths are relative to `llm_efe_picbreeder/`. Both arms exist: src/llm_efe_picbreeder/plasticity/p4_runner_core.py:2570 (spans) and :2687 (unconfined). Their loop, train_modular_single_task (:1542), has no validation and no stopping. The flag validation_selection caches the validation split (:6032) but scores it after the last step only (:2144), in order to pick m. The flag norm_matched_free_residual (:2785) is a different control: it retrains an unconfined direction at the per-token norm of a finished span, by default that of m=256. To write: (1) checks and snapshots in the loop (ValidationEarlyStopper, grafting/stage2_controls.py:269, and compare_at_matched_lift, :218, can be reused); (2) a list of arms to run, since run_suite_c1_seed always trains all 13; (3) a bypass of the guard at :5925 to 5932, which demands a Suite A checkpoint for every seed (five exist, and these arms do not use them) and stops any ten-seed run; (4) norm and firing rate on T0 (_collect_task_deltas, :1885, accepts the T0 pack; the audit is limited to m=256 at :2586), per-prompt KL (compute_kl_divergence returns per_sample_kl, which is discarded), the norm swap (match_edit_norm, plasticity/kv_residual_graft.py:268) and a constant gate (with_router exists). Give the runs their own output_root: the runner writes <output_root>/runs/c1_seed_<s>.json (:6117) and would overwrite the registered files, which are not under version control.

**If confirmed.** The abstract's one positive sentence is replaced: at equal gain the span changes T0 by the measured ratio, and the factor of five was a matter of training length. The answer to the title becomes that confinement to 64 atoms acts as a brake on learning, and the best arm of the study is likely to be an unconfined edit that is routed, frozen after its task and stopped on validation data. "Edits without a span overfit" becomes a statement about the step budget.

**If refuted.** The result stands in the form that the introduction demands, at equal gain, and can be stated without the present reservations. E2 then decides which property of the subspace is responsible.

**Confounds.** The validation split has 16 prompts per task in the same two sentence frames as training, so the stopping point is noisy and rewards the frame. Both arms use one learning rate; an unconfined edit at 0.003 might trace a better curve. T0 is reached only through router errors in the domains of T5 and T6, which is why forced firing is recorded. KL is computed in bf16, but at values far above its rounding floor.

**Depends on.** Nothing. Its arms, stopping rule and arm filter are shared by E2, E3 and E6, which should run at the same commit.

### E2. Is it the dictionary? Random and principal-component subspaces of 64 dimensions

**Claim.** At equal gain, a random 64-dimensional subspace, drawn anew for every seed, changes the output on T0 as much as the 64 recruited SAE atoms do, to within a factor of 1.5 on both models.

**Sentence at stake.** Abstract: "Whether a random subspace would do the same was not tested." Introduction: "As no other subspace of this size was tried, this result supports confinement as such, and not SAE atoms in particular." Conclusion: whether it matters that the span is one of SAE atoms is left open. The title is at stake as well.

**Why it matters.** The title names SAE spans, and recruiting atoms is the method of the second series. Stored data suggest that the recruited atoms are placed little better than chance: the unconfined rank-4 edit has 0.268 (Gemma-3-1B) and 0.215 (Gemma-2-2B) of its norm inside the 64 recruited atoms, where a random direction would have 0.236 and 0.167 (cos psi_64, Table of off-span energy and dark_matter_audits in the C1 files). The draft already cites SAEs with random directions that match trained ones in causal editing (korznikov2026sanity) and a LoRA study in which removing a random subspace had no effect while a principal one did (jin2026forgetting), so either outcome has a precedent.

**Design.** Two new arms beside those of E1. (a) 64 random orthonormal directions, redrawn for every seed and task. (b) A principal-component span: the mean direction and the leading 63 right singular vectors of the task's own 128 training residuals at the scored positions. Value module, read rank, rate, steps, cap, router, anchors, read-matrix seeds and minibatches are those of the recruited arm. Ten seeds, both models, validation checks and equal-gain rule of E1, applied pairwise against the recruited arm. Check on one seed per model: a complete random basis (m = d) should come close to the unconfined edit, which shows that writing through a basis changes little by itself (Adam is not invariant to rotation, so exact agreement is not expected). The relative norm is recorded and the norm swap of E1 repeated, so that dictionary, dimension and norm can be told apart.

**Primary outcome.** ln of the ratio of KL on T0 (random / recruited) at equal gain, one value per seed. Equivalence: exact two-sided sign-flip tests against ln 1.5 and ln(1/1.5), both at 0.05, per model, Holm over the two models, with the 95% paired-t interval. The principal-component arm is tested in the same way as a secondary outcome.

**Prediction.** Ratio 0.8 to 1.25. At equal steps the random span should learn more slowly and end with a held-out lift 0.1 to 0.3 nats lower, because it catches 1.3 (Gemma-3-1B) and 1.7 times (Gemma-2-2B) less of the energy of the unconfined edit (0.056 against 0.072, and 0.028 against 0.046). For the principal-component span no stored value gives a size; I expect it to learn faster than the random one.

**Kill criterion.** Refuted if the interval lies entirely above 1.5 (SAE atoms protect better than chance directions) or entirely below 1/1.5 (they protect worse) on either model. Confirmed only if it lies inside the bounds on both. If the best validation lift of the random arm stays more than 0.3 nats below that of the recruited arm, this is reported as a cost of the random span whatever the KL shows.

**Power.** C1 seed files, final_forget_kl_t0: the log T0 change of m=64 has an SD over seeds of 0.136 and 0.034, and the paired log ratio of two spans (m=64 against 256) one of 0.200 and 0.061. Redrawing the subspace adds an unknown amount; planned with 0.30. Smallest detectable difference at ten seeds: 0.30, a factor of 1.35. Interval half-width: a factor of 1.24. If the true ratio is 1, each of the two bounds is rejected with power 0.96. Floor 0.002.

**Cost.** 40 new runs (2 arms, 10 seeds, 2 models) at 3.5 and 4.0 min as in E1 (measured 2.6 and 3.0 min for the recruited arm, plus validation), 150 min, and two check runs: about 2.6 h. The recruited and unconfined arms come from E1.

**Code status.** Exists in part. controls.random_subspace_m trains arms dyn_randsub_m{m} (p4_runner_core.py:2741 to 2783) with the module, router, rate, steps and seeds of the recruited arm and a Haar-random orthonormal basis (random_orthonormal_atom_basis, plasticity/dynamic_sae_graft.py:239). Two settings make it miss the paper's question. The switch --controls asks for m=256 (:486), where Gemma-3-1B shows no advantage to explain, so 64 has to be set in the YAML. And the basis depends only on the task slot and a fixed seed, 20261209 (:2747 to 2751), so that all training seeds share one subspace per task and their spread says nothing about random subspaces; the training seed must enter the basis seed (one line). The principal-component basis has to be written, about 15 lines; the decomposition in populate_task_slot (dynamic_sae_graft.py:734 to 745) can be reused.

**If confirmed.** The paper can say that 64 directions of any kind do what 64 SAE atoms do. Title and abstract then speak of confinement to a low-dimensional subspace, the recruitment step is shown to be unnecessary for protection, and limitation 1 becomes a result.

**If refuted.** If the recruited atoms protect better, this is the first evidence in either series for the dictionary, and the title stands with a control behind it. If they protect worse, recruitment by feature activity picks harmful directions, which is a finding too.

**Confounds.** The router scores SAE features in every arm (weight 0.35), so the dictionary still decides when an edit fires. Recruited atoms are not orthogonal (mean smallest singular value 0.63 at m=64 on Gemma-3-1B), so equal coefficients give edits of different size; the equal-gain rule and the recorded norm cover this. The principal components are fitted on the training tokens.

**Depends on.** E1 for the code and for the recruited and unconfined arms. If E1 finds no advantage at equal gain, E2 still decides whether the atoms buy more gain per step than chance directions.

### E3. LoRA behind the same router, with one frozen module per task

**Claim.** At equal gain, rank-4 LoRA modules behind the same router, one frozen module per task, change the output on T0 to T5 less than twice as much as the 64-atom span does, on both models.

**Sentence at stake.** Suite C1 section: "Whether a dense adapter behind the same router would forget as little is not known, since router-gated versions of LoRA and of the LoReFT-style edit were not run." Abstract: "the output on earlier skills changes 6 and 29 times less than under an O-LoRA trained for as many steps." Limitation 2.

**Why it matters.** All adapters in the paper are always on and all grafts are routed, so the headline factors compare two things at once. An unconfined residual edit with router and storage already reaches 5.6 and 12.1 of them. The routed LoRA is the published design (MELO) that the protocol section says was not run. One reference arm also settles two further limitations: an O-LoRA that is stopped on validation data, as the plan had named, and more than one task order.

**Design.** (a) Routed LoRA, rank 4, alpha 8, on the query and value projections of the tail layers: ten seeds, both models, validation checks and equal-gain rule of E1 against the span arm of E1. (b) Reference: always-on O-LoRA from the unedited model, stopped on validation data, at the rate that validation chose most often in Suite B2 (0.003 on Gemma-3-1B, 16 of 30 fits; 0.00033 on Gemma-2-2B, 20 of 30), each seed with its own random order of the six tasks. Only this arm needs new orders. A routed module is trained alone, and the router takes the maximum over all keys, so that the final state of a routed arm does not depend on the order; one permuted run of the span, with seeds tied to the task, checks this. (c) Optional, after the repair below: routed LoReFT-style edit of rank 4. It is close to the unconfined edit of E1 and therefore second in line.

**Primary outcome.** ln of the ratio of KL on T0 to T5 (routed LoRA / span) at equal gain, one value per seed. Exact two-sided sign-flip test against ln 2, per model, Holm over the two models. Secondary: final accuracy of the span minus that of O-LoRA over the ten pairs of seed and order.

**Prediction.** Ratio 0.7 to 1.6. On T1 to T5 all routed arms are near zero because their modules are frozen and share the same keys (0.0030 and 0.0002 nats for the span, 0.0167 and 0.0006 for the unconfined edit), so the ratio is decided on T0. Against the always-on O-LoRA the routed LoRA should change T0 to T5 at least ten times less. Accuracy lead of the span over the stopped O-LoRA: about +1.5 points on Gemma-3-1B and +4.6 on Gemma-2-2B, the stored differences against the Suite B2 runs in one order.

**Kill criterion.** Refuted if the 95% interval of the ratio lies above 2 on either model: the span then protects better than an adapter with the same router and storage. Confirmed if it lies below 2 on both. A true ratio near 1.6 will most likely stay undecided (power 0.44) and is then reported as an interval.

**Power.** C1 seed files, final_forget_kl_t0_t5: paired log SD between the two routed arms 0.218 and 0.082; between always-on LoRA and the unconfined edit 0.134 and 0.141. Planned with 0.35: detectable factor 1.42 at ten seeds, power 0.93 for a true ratio of 1.3 and 1.00 for 1.0. Accuracy, span m=64 minus Suite B2 O-LoRA: SD 2.92 points (0.65, -1.30, 2.34, -0.39, 6.12) and 2.30 points (2.08, 7.03, 3.65, 3.12, 7.03), so ten pairs detect about 2.9 and 2.3 points. The secondary outcome can thus decide the lead on Gemma-2-2B but can only bound it on Gemma-3-1B.

**Cost.** Measured per arm and seed in the C1 files: LoRA 3.1 and 4.0 min, O-LoRA 3.5 and 4.6 min, LoReFT-style 3.0 and 3.9 min. With one minute for validation: routed LoRA 10 x 4.1 + 10 x 5.0 = 91 min; O-LoRA in ten orders 10 x 4.5 + 10 x 5.6 = 101 min; together 3.2 h. The optional LoReFT-style arm adds about 1.5 h.

**Code status.** router_gated_peft: true trains two arms after all others (p4_runner_core.py:2933 to 2986). The LoRA arm, RoutedPerTaskTailLoRA (plasticity/baselines_p4.py:897), does what the paper needs: same hybrid router with T0 anchors, same gate, loss, steps and seeds, one pair of factors per task and projection, earlier tasks frozen, no change on tokens that no module claims. It has no cap on the edit, no KL penalty, and a rate of 0.001. The LoReFT arm, RoutedPerTaskLoReFTGraft (:722), does not do what its docstring says. _loreft_delta (:715) returns an edit in raw residual units, while apply_radial_cap (grafting/sae_span_graft.py:217) expects one relative to the residual norm and multiplies by that norm (calls at :784 and :812). I ran the class on synthetic tensors at the residual norms of the two models (15,773 and 346): after one Adam step the edit is as large as the residual itself (relative norm 1.00; the unconfined edit is at 0.001). The unit test uses vectors of norm near 1 and cannot see this. Repair: divide by the residual norm at both calls and test at a realistic norm. To write besides the parts of E1: a validation check in train_peft_task (:1708) and a per-seed renaming of the cached splits for the task order.

**If confirmed.** The factors of 6 and 29 become a statement about routing and separate storage, which LoRA enjoys as well. The abstract names the routed LoRA as the comparator, and limitation 2 and the remark that the MELO design was not run are removed.

**If refuted.** The span beats an adapter that shares its router and storage. This would be the strongest form of the paper's positive claim and should lead the abstract.

**Confounds.** A LoRA module has 114,688 or 153,600 parameters and acts in all tail layers, a span module about 4,900 or 9,500 at one layer, so the arms differ in more than the span. LoRA has no cap. The fixed rate of O-LoRA is taken from Suite B2, where it was selected with a warm start on T0.

**Depends on.** E1 for the span arm and the stopping rule. The LoReFT-style arm must not be run before the repair.

### E4. Static steering that is not told the skill, with Suite A re-evaluated in float32 from the stored checkpoints

**Claim.** Static CAA that is not told the skill of a prompt still reaches the graft's lift at less than five times the graft's off-topic KL, on at least two of five seeds of each model, so that the refutation of P3-H2 does not depend on the label.

**Sentence at stake.** Suite A section: "Since the static arms were told the skill of each prompt, these ratios understate what the graft would gain over a label-free static vector by an unknown amount", and, on Gemma-2-2B, "only one seed has been measured above rounding". Verdict table, row P3-H2: "Ratios of 1.3 to 6.0 on Gemma-3-1B, and of 1.4 and 2.5 on the one Gemma-2-2B seed evaluated in float32". Introduction: "at equal gain its advantage over static steering is a factor of 1.3 to 6.0". Limitation 3.

**Why it matters.** Two named gaps can be closed by evaluation alone. The files outputs/paper3/p3_suite_a_*/checkpoints/seed_*.pt hold the evolved grafts, both MLPs, the LoReFT-style edits, the CAST-style gate, the residual MLP and the CAA vectors of all five seeds of both models. No evolution and no training is needed, although the roadmap plans a rerun of 6 to 7 h per model for this. The outcome on Gemma-3-1B is open: with the rounding plateau removed, the labeled CAA ratios there reach 5.2.

**Design.** Evaluation only, everything in float32. For each of the ten stored grafts: lift on the 128 test prompts and KL on WikiText-2. For CAA and for SAE clamping: strength sweeps from 2^-8 to 4 times the calibrated value in three forms, namely with the true label (as in the paper), as the equal blend of the eight vectors, and as the one vector with the best lift on the Suite A validation split. The better of the two label-free forms is chosen on validation data. The labeled sweep is the positive control and must reproduce the stored float32 values on Gemma-2-2B (CAA KL 6.4e-3 at the calibrated strength, 3.9e-4 at a quarter of it). In the same pass all stored arms of the Suite A table are evaluated in float32. If a label-free arm never reaches the graft's lift, the KL at its highest lift enters as a marked lower bound.

**Primary outcome.** r = off-topic KL of label-free CAA at the graft's lift, divided by the graft's KL, one value per graft. The registered clause (r below 5 on at least two of five seeds) is applied per model. Exact two-sided sign-flip test of ln r against ln 5 over the ten grafts of both models. SAE clamping is secondary, with the same test.

**Prediction.** CAA: r about 3 to 4 on Gemma-3-1B and 2.8 on Gemma-2-2B, so the refutation stands, on Gemma-3-1B with little room. SAE clamping: r about 18 to 22, above 5 on nearly every seed. Basis: stored labeled ratios (geometric means 2.2 for CAA and 3.7 for SAE on Gemma-3-1B in bf16; 1.4 and 2.5 on the float32 seed of Gemma-2-2B) times 1/c^2, where c is the mean cosine of the eight vectors with their blend. I computed c = 0.87 and 0.70 for CAA and 0.41 and 0.37 for SAE atoms from the checkpoints, i.e., factors 1.3, 2.0, 6.0 and 7.3. This assumes a lift that is linear and a KL that is quadratic in the strength.

**Kill criterion.** Refuted if on either model fewer than two of five seeds have r below 5 for label-free CAA: the registered refutation clause is then met only because the static arm was given the answer. If the labeled control does not reproduce the stored float32 sweep, the run is not interpreted.

**Power.** From arms and static_strength_sweep in runs/seed_*.json of both Suite A folders: the log SD of the matched-lift ratio over seeds is 0.36 (CAA) and 0.54 (SAE) on Gemma-3-1B (per seed 2.5, 3.2, 1.8, 1.3, 2.8 and 4.2, 6.1, 3.3, 1.6, 5.5) and 0.37 for both on Gemma-2-2B. With 0.40 and ten grafts the test detects a factor of 1.5 away from 5, i.e., ratios below 3.3 or above 7.5. The predicted pooled ratio near 3 gives power above 0.9; a ratio of 4 on Gemma-3-1B alone would stay undecided there. Pooled floor 0.002.

**Cost.** No training. On Gemma-2-2B 36 labeled strength points took 17.7 min including two model loads (time stamps in outputs/paper3/p3_11_fp32_floor_test_gemma2.log and .json), i.e., about 27 s per point. Per model: 22 labeled points (10 min), about 44 label-free points at roughly a third of the time each (one off-topic pass instead of eight; 6 min), and about ten stored arms on five seeds (7 min). About 30 min on Gemma-2-2B and less on Gemma-3-1B, under 1 h in all.

**Code status.** Evaluation code exists in src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py: evaluate_static_strength_point (:2638), run_static_strength_sweep (:2667), evaluate_arm_uniform (:2261) and the float32 evaluation copy of the model (:4591). The true label enters in _apply_arm_on_batch (:2189 to 2214). Leaving the label out is not enough, because the function then applies the vector of the first skill (:2215). The equal blend exists as set_active_skill(None) in grafting/baselines_graft.py:111. To write: a loader that rebuilds the arms from the checkpoints (the Suite B scripts do it for the graft, scripts/run_p3_suite_b_gemma3.py:1853) and a label-free option, about 150 lines. Write the results to a new folder.

**If confirmed.** "By an unknown amount" is replaced by a measured factor, P3-H2 is refuted without the label and in float32 on five seeds of both models, and the withheld KL entries of the Suite A table can be printed.

**If refuted.** The row P3-H2 must say that the refutation rests on a comparator that was told the answer. The evolved graft then has an advantage at equal lift over static steering as it would be used in practice, its first in the paper.

**Confounds.** The labeled off-topic KL is a mean over eight vectors, the label-free one belongs to a single vector. The lifts on Gemma-2-2B are near 0.01 nats, so the ratio concerns very small edits. The grafts were evolved in bf16. A blend is only one way to do without the label, which is why the best single vector is tried as well.

**Depends on.** Nothing. It can run first.

### E5. What limits the fixed-span series: the eight atoms or the evolved reader?

**Claim.** The eight fixed atoms of the first series gain at least 0.3 nats of held-out log-probability over the six tasks on both models if they are written by the rank-4 reader and the per-task storage of the second series (the evolved graft gains 0.00 and 0.01).

**Sentence at stake.** Suite C1 section: "The ceiling of the fixed-span series cannot, therefore, be assigned to the span alone: eight atoms, a small cap, a 16-dimensional read and fewer than one hundred parameters act together there." Discussion: "What confinement to eight fixed atoms buys is the small collateral of a small edit." Abstract: "An evolved graft that writes in eight fixed directions changes unrelated output little because it changes little at all."

**Why it matters.** Half of the paper is a negative result on confinement to eight atoms, but the arm that failed was an evolved network with 61 to 97 parameters behind a cap of 4 to 10% of the residual norm. If the same eight directions can carry the tasks, the first series tested the reader and not the span. The arm with a raised cap was meant to settle this and did not, because its gain was left small.

**Design.** Two arms in the Suite C1 stream: the eight curated atoms of the first series, the same for all tasks, and eight atoms recruited for each task. Both use the value module of the second series (rank-4 linear read of the full residual, one frozen module per task, cap 1.0, same router, anchors, rate, steps and seeds). Ten seeds, both models. The second arm separates the choice of the eight atoms from their number. Manipulation checks: relative edit norm above 0.1 on own-task tokens, and a fall of the training loss of at least 1 nat. The T0 change of the fixed-atom arm is reported with its gain.

**Primary outcome.** Final held-out lift averaged over T1 to T6 of the fixed-atom arm, one value per seed. Exact two-sided sign-flip test against 0.3 nats, per model, Holm over the two models.

**Prediction.** +0.4 to +0.6 nats and a final accuracy of 27 to 31% (unedited 22.5 and 23.8%). Basis, one seed on Gemma-3-1B at 50 steps (outputs/paper4/p4_plasticity_diag/arms): eight recruited atoms with separate storage gain +0.61 nats and end at 32.9%; the eight fixed atoms with a dense shared reader of 1,208 parameters gain +0.46 on the current task and reach 28.3%; with the evolved graph and a scaled gain they gain +0.23.

**Kill criterion.** Refuted if the 95% interval lies below 0.3 nats on either model: the eight directions are then the limit there.

**Power.** The final lift of the smallest span run so far, m=16, has an SD over seeds of 0.018 nats on Gemma-3-1B (0.829, 0.840, 0.805, 0.829, 0.799) and 0.020 on Gemma-2-2B (0.820, 0.786, 0.790, 0.815, 0.774; C1 files, final_avg_lift_t1_t6). Even with three times this spread, ten seeds detect 0.06 nats, and the predicted distance from the margin is at least 0.1. Floor 0.002.

**Cost.** 40 runs at the times measured for m=16, 2.4 min (Gemma-3-1B) and 3.05 min (Gemma-2-2B): 48 + 61 = 109 min, 1.8 h. The fixed-atom arm alone takes 55 min.

**Code status.** The recruited arm needs no code: m_grid: [8] in the YAML, since atoms for m=8 are always recruited (p4_runner_core.py:6049). The fixed-atom arm passes atom_bank.decoder_atoms instead of recruited_atoms at :2580, about ten lines. The arm filter and the checkpoint bypass of E1 are needed for ten seeds.

**If confirmed.** The refutations of P3-H1 and P3-H5 concern a small evolved reader behind a small cap, and not eight SAE directions. The abstract's second sentence, the first paragraph of the discussion and the conclusion have to be re-attributed. The arm also gives the first measurement of what confinement to eight atoms costs at a real gain.

**If refuted.** The ceiling can be assigned to the eight fixed directions, and the reservation that it cannot be assigned to the span alone is dropped.

**Confounds.** Reader, cap and storage change together, so success shows that the eight atoms suffice and not which of the three was missing. The atoms were curated for the eight base skills, to which the six tasks belong, and are no arbitrary eight. The gain includes the learning of sentence frames, above all on T3.

**Depends on.** The arm filter of E1; otherwise nothing.

### E6. The number of atoms as a brake on learning

**Claim.** At equal gain, spans of 16 and of 256 atoms change the output on T0 by amounts that differ by less than a factor of two on both models (12.7 and 4.6 at equal steps).

**Sentence at stake.** Suite C1 section: "It depends on the size of the span: at m=256 the advantage on T0 is not resolved on Gemma-3-1B ... and falls to a factor of 2.4 on Gemma-2-2B", and the choice of an "intermediate size" in the introduction and the conclusion.

**Why it matters.** It tests the mechanism behind E1 with a dose. If the number of directions acts only through the speed of learning, one statement covers all three limits that the section lists, and the paper gains a finding of its own: at equal gain a span does nothing that a shorter training would not do. Stored pattern at equal steps: the log of the T0 change rises by 0.65 (SD 0.04, Gemma-3-1B) and 0.48 (SD 0.03, Gemma-2-2B) per unit of log dimension from 16 atoms to the full space, while the final training loss falls from 3.81 and 3.68 (16 atoms) over 2.59 and 2.75 (64) and 0.76 and 1.56 (256) to 0.12 and 0.36 (no span).

**Design.** New arms m=16 and m=256 with the validation checks of E1; m=64 and the unconfined edit come from E1 and complete the series. Equal-gain rule as in E1, applied to m=16 against m=256. A third arm manipulates the presumed cause directly: the unconfined edit with the learning rate of its write matrix lowered by sqrt(64/d), i.e., from 0.01 to 0.0024 (Gemma-3-1B) and 0.0017 (Gemma-2-2B), and everything else unchanged. Manipulation check: its training loss must end above 1 nat, and its T0 change at the registered last step must fall at least twofold below that of the unconfined edit of E1. Ten seeds, both models.

**Primary outcome.** ln of the ratio of KL on T0 (m=256 / m=16) at equal gain, one value per seed. Exact two-sided sign-flip test against ln 2, per model, Holm over the two models.

**Prediction.** Ratio 1.0 to 1.5. Basis: over 25 runs per model the T0 change that a module adds is almost a function of the fall in its training loss (r = 0.88 to 0.97), whatever the number of directions. The slowed unconfined edit should end near the 64-atom arm, at 0.15 to 0.35 nats instead of 0.75 and 0.67.

**Kill criterion.** Refuted if the 95% interval of the ratio lies above 2 on either model: fewer directions then give a better trade-off at equal gain. Confirmed if it lies below 2 on both.

**Power.** C1 seed files, final_forget_kl_t0: SD of the paired log ratio m=256 / m=16 at equal steps 0.203 (Gemma-3-1B) and 0.060 (Gemma-2-2B). Planned with 0.35 because of the stopping rule: detectable factor 1.42; power 0.99 if the true ratio is 1.2, 0.63 if it is 1.5. Floor 0.002.

**Cost.** 60 runs (3 arms, 10 seeds, 2 models) at 3.5 and 4.0 min as in E1 (measured without validation: 2.4 and 2.5 min on Gemma-3-1B, 3.0 min on Gemma-2-2B): 225 min, 3.75 h. Without the slowed arm 2.5 h.

**Code status.** Both spans are in the registered grid (m_grid, p4_runner_core.py:2570). Snapshots and stopping come from E1. The slowed arm needs two parameter groups in the optimizer at :1556, about five lines.

**If confirmed.** The dependence on m is explained: the number of atoms sets how fast the edit learns, and the change elsewhere follows what has been learned. The recommendation of an intermediate span is withdrawn in favor of a stopping rule.

**If refuted.** Fewer directions protect at equal gain. Small spans become the recommended design, the result extends beyond the one size at which it was found, and E2 gains weight.

**Confounds.** The comparison sits at the gain of the 16-atom arm (about 0.8 nats), where all T0 changes are small, though well above the rounding floor of about 4e-4 nats. Atoms are nested, so that the 256-atom span contains the 16 atoms. The factor sqrt(64/d) equalizes the growth of the write vector and not that of the gain.

**Depends on.** E1 (code and two arms). Lower priority if E1 is refuted.

### E7. Evolved graphs against rewired graphs with the same number of trainable parameters

**Claim.** After an edit that couples four skills, an evolved graph keeps at most 0.15 more of its base-skill lift than graphs with the same units, fan-in and number of trainable parameters but randomly drawn connections.

**Sentence at stake.** Abstract: "no result of either series shows an advantage of evolved wiring." Introduction: the comparison of an evolved graph with a random one "that has as many trainable parameters, was not validly made". Discussion: "Whether the same is true of adapters remains open." Limitation 4.

**Why it matters.** The stored data do not show a null here but an unresolved lead for evolution in the one cell that is not at the floor. On the incompatible Adam edit of Suite B1 the graft keeps 0.47, 0.54, 0.00, 0.07, 0.34 (Gemma-3-1B) and 0.70, 0.08, 0.13, 0.09, 0.29 (Gemma-2-2B, float32) of its lift on the untouched skills. The random mask keeps 0.03, 0.23, 0.01, 0.06, 0.36 and 0.00, 0.00, 0.00, 0.00, 0.64. The mean difference is +0.14, SD 0.29, interval [-0.07, +0.35], 7 of 10 graphs, p = 0.15, and the mask had about twice the parameters. A valid control turns this into a result either way.

**Design.** Only the incompatible target under Adam in the registered dormancy cell of Suite B1, because after the compatible edit every sparse graph keeps 0 to 18% and there is nothing to compare. Evolved graphs: the three stored for each checkpoint (graft, no-EoT graft, direct-goal NEAT), five seeds, two models, 30 graphs. For each, four graphs whose connections are redrawn, with equal layer widths, activations, fan-in and trainable parameters, fitted to the evolved graph's output before the edit; and the evolved wiring refitted from random weights by the same procedure, which tells wiring from weights if a difference appears. The three evolved graphs of a seed are averaged, which gives ten blocks. Check fixed in advance: a rewired graph counts only if its lift before the edit is at least two thirds of that of its evolved graph; exclusions are reported. The measure can detect retention: in the same cell the dense port keeps 56 and 41% and the small MLP 68 and 49%.

**Primary outcome.** Share of the lift on the seven untouched skills that remains after the edit, evolved minus the mean of its rewired graphs, one value per block (seed and model). Exact two-sided sign-flip test against zero over the ten blocks, and the 95% paired-t interval against the bound of 0.15.

**Prediction.** Between 0 and +0.10. Basis: the stored +0.14 against a mask with about twice the parameters, and the companion image study, in which random sparse graphs behave as evolved ones do.

**Kill criterion.** Refuted if the mean difference is positive with p at most 0.05 and the interval reaches beyond 0.15: evolved graphs then keep more. Confirmed if the upper limit of the interval lies below 0.15.

**Power.** Sources: outputs/paper3/p3_suite_b_gemma3_1b/runs/b1_seed_*.json, p3_suite_b_gemma2_2b_v5_b1/runs/b1_seed_*.json and p3_suite_b_gemma2_2b_pilot_fp32/runs/b1_seed_42.json. SD of the paired difference in the share kept: 0.288 for one evolved and one random graph. Averaging three evolved graphs per block and four rewirings per graph would lower it to 0.13 to 0.17 if the graphs of a seed are independent, which cannot be checked beforehand. Ten blocks then detect 0.13 to 0.17, and the interval half-width is 0.09 to 0.12, so that a true difference near zero can confirm the claim. For the stored difference of 0.14 the power is roughly 0.65 to 0.85. Floor 0.002.

**Cost.** Per model 15 evolved graphs x 6 cells = 90 cells. Measured (wall_time_s of Suite B1 divided by its 64 cells): 41 s on Gemma-3-1B and 51 s on Gemma-2-2B, i.e., 62 + 77 min. Fitting one random graph takes 13 s (random_sparse_distill.wall_time_s): 75 fits per model, 17 min each. Together about 2.9 h.

**Code status.** The matched control exists and is now the default: RandomSparseMaskControl(match="trainable") in src/llm_efe_picbreeder/grafting/baselines_graft.py:983 redraws the sources of the evolved connections layer by layer (_RewiredGraphRouter, :929), keeps units, activations, fan-in and carrier connections, and trains as many parameters as the evolved graph; tests/test_p3_grafting.py checks the count. The Suite B scripts use it because they pass no match argument (scripts/run_p3_suite_b_gemma3.py:1079, run_p3_suite_b_gemma2.py:1130), but they build one random graph per seed, the better of two fits, for the graft only. To write: a loop over the 30 stored graphs and four rewiring seeds restricted to one cell, an option that keeps the evolved sources (three lines) and an output folder of its own; about 100 lines. No evolution is needed.

**If confirmed.** The paper can state that evolved graphs were compared with random graphs of the same size and keep no more. Limitation 4 is removed, and the result joins the one of the image study.

**If refuted.** The series has a positive result on evolved structure. The abstract's last sentence is withdrawn, and the refitted arm says whether wiring or weights are responsible.

**Confounds.** Rewired graphs are fitted to imitate the evolved graph and may reproduce the base skills less well; the share kept and the two-thirds rule address this. The graft hardly learns the coupled target, so the comparison concerns the loss of old skills and not a trade-off. The lifts on Gemma-2-2B are near 0.01 nats, which makes shares noisy. Averaging over models assumes that they answer the same question.

**Depends on.** Nothing; the stored checkpoints suffice.

### Judged not worth testing

- {"idea": "Running the stage-2 controls as they stand, with the switch --controls", "why": "It would answer little and could do damage. It trains the random subspace at m=256 only, where Gemma-3-1B shows no advantage to explain (0.696 against 0.746 nats, 2 of 5 seeds), with one fixed draw for all seeds. It trains a routed LoReFT-style arm that contains a units error, a norm-matched arm tied to m=256, validation scores after the last step only, and twelve further arms in Suite C3. It repeats all 13 registered arms, 40 and 58 min per seed. With the default output_root it overwrites the registered seed files, which are not under version control."}
- {"idea": "The coded norm-matched unconfined arm (norm_matched_free_residual) as the test of 'is it the norm?'", "why": "It cannot fail in the way that matters. The single-seed diagnostic shows that the 64-atom edit is larger than the unconfined one (relative norm 0.404 against 0.268 on T1), so matching the norm would enlarge the unconfined edit, which would also be as overtrained as before. The gap would probably widen and look like support for the span. The norm swap in E1 answers the question by evaluation alone."}
- {"idea": "Varying the rank or the parameter count of the unconfined edit", "why": "The stored rank-1 arm answers it. It has 21,528 active parameters on Gemma-3-1B, fewer than the 36,906 of the 64-atom span, and still changes T0 4.2 and 3.6 times as much as the span (0.659 and 0.461 nats). Fewer parameters or a lower rank do not give the span's advantage at equal steps."}
- {"idea": "Another task order for the routed arms", "why": "Their final state does not depend on the order. Each module is trained alone with the score of its own key, and the router takes the maximum over all registered keys, so only the seeds, which are tied to the step, would change. The paper can say this now. Orders matter for the always-on baselines, and E3 varies them there."}
- {"idea": "Evolving Suite A again in order to evaluate it in float32", "why": "The trained arms of all ten runs are stored as checkpoints. Evaluation in float32 is part of E4 and takes under an hour, against the 6 to 7 h per model planned in the roadmap."}
- {"idea": "The radius-only arm with its gain scaled to the cap, on five seeds", "why": "It would take about 27 min and decide nothing new. On one seed the scaled graft gains 0.23 nats (cap 1.0) and 0.34 nats (cap 2.0) when a task is learned, keeps -0.02 and +0.03 on T1 to T5 at the end, and stays at 22.9% accuracy. The open question is whether the eight atoms or the reader set the limit, and E5 asks that directly."}
- {"idea": "Other dictionaries, widths or layers at 64 atoms", "why": "Before E2 this compares dictionaries without knowing whether a dictionary matters. If a random subspace does as well, the comparison has no object."}
- {"idea": "The learning-rate sweep and further arms in the shared bank (Suite C3)", "why": "The block mask is written by hand from the task labels, so every outcome concerns parameter isolation, which is established, and none concerns evolved structure. The coded sweep adds twelve arms at 2.5 and 3.3 min each per seed, nearly 6 h for five seeds on both models."}
- {"idea": "Token decay on more prompts, longer generations or persistence windows", "why": "The paper already says that decay removes repetition because it switches the edit off, and that others have shown this. No outcome changes that sentence. Whether a stopped unconfined edit still repeats itself is the more useful question, and E1 records it."}
- {"idea": "Faithful reimplementations of WISE, GRACE and LoReFT", "why": "This is a large effort, while the paper limits its claims to arms in the style of these methods. The design question behind them, routing with separate storage, is answered by the routed LoRA of E3."}
- {"idea": "A sweep of router keys and thresholds on the base skills", "why": "Worth running only if E1 leaves an advantage for the span. In Suite C2 an exchange of the key alone lowers near-miss KL from 0.077 to 0.028 and from 0.075 to 0.030 nats at unchanged accuracy, so a better key may do what the span does. If needed, it is an evaluation on the modules of E1 (22 and 42 s per key in Suite C2)."}

### Corrections to the brief, some of which concern the papers

- router_gated_peft does not deliver both routed arms as described. The routed LoRA is sound. The routed LoReFT-style arm passes an edit in raw residual units to a cap that expects an edit relative to the residual norm (plasticity/baselines_p4.py:715, 784, 812; grafting/sae_span_graft.py:217). On synthetic tensors at the residual norms of the two models its edit is as large as the residual after one optimizer step. The unit test works with vectors of norm near 1 and does not see it. The arm must be repaired before it is run.
- random_subspace_m does not, as coded, test what the draft calls missing. The switch --controls sets it to 256, whereas the result to be explained is at 64, and the random subspace is the same for every training seed, so that five or ten seeds would amount to one draw per task (p4_runner_core.py:486 and 2747 to 2751).
- The draft says that a difference in edit norm at 64 atoms cannot be excluded. That holds for the five-seed runs, but the stored single-seed diagnostic has the number: on T1 of Gemma-3-1B at 50 steps the relative norm is 0.306 (16 atoms), 0.404 (64), 0.357 (256), 0.273 (unconfined, rank 1) and 0.268 (rank 4) (outputs/paper4/p4_plasticity_diag/arms/*.json, t1_mean_rel_edit_norm; read rank 8 and a different router). The 64-atom edit is larger there, so a smaller norm is an unlikely explanation.
- The arms of the positive result had equal steps, not equal training: mean final training loss 2.59 and 2.75 for the 64-atom span against 0.12 and 0.36 for the unconfined edit. The draft's sentence that the smaller change is not bought with a smaller gain holds for held-out accuracy at the registered last step only.
- "Untouched skills" needs a qualification. Of the T0 change, 88 to 97% appears when the modules of T5 and T6 are added, and these tasks are built on three of the eight base skills: legal, systems and macroeconomics (grafting/benchmark_suites.py:1494 to 1505). In the diagnostic, whose router differs from that of Suite C1, 7.6% of the scored T0 tokens were sent to a module. The share was not stored for Suite C1.
- The ten-seed presets of the merged draft cannot run Suite C1. The runner demands a Suite A checkpoint for every seed (p4_runner_core.py:5925 to 5932), and five exist per model. The routed arms do not use these checkpoints, so a filter over the arms solves this without new evolution. There is no such filter now: every C1 seed trains all 13 arms (the other two of the 15 are decay views).
- Suite A in float32 needs no evolution. The checkpoints hold every trained arm of the five seeds of both models. The stored wall times are 55 to 74 min per seed on Gemma-3-1B and 80 to 87 min on Gemma-2-2B, and on seed 42 evolution takes only about half of that (29 and 43 min).
- The note docs/p3-11-matched-lift-design_2026-12-20.md says that a static evaluation takes under a second. The time stamps of the float32 floor test give about 27 s per labeled strength point on Gemma-2-2B. The cost of E4 is based on the time stamps.
- On evolved against random graphs the stored data show an unresolved lead for the evolved graphs after the incompatible edit of Suite B1 (+0.14 of the base-skill lift, 7 of 10 graphs, p = 0.15), against a mask with about twice the parameters. The abstract's sentence that no result shows an advantage of evolved wiring remains correct, but the draft does not mention this lead.
- RandomSparseMaskControl(match="trainable") is, as the brief says, the new default, and the Suite B scripts pick it up without a change. They still build only one random graph per seed, the better of two fits, so a comparison over several random graphs needs a loop.

## Paper 1

### V1. The positive control at 150 human-bred networks instead of three

**Claim.** On a composite of the paper's five proxies, each signed toward feature reuse, human-bred Picbreeder networks score higher than rewirings of their own parts when 150 of them are measured instead of three.

**Sentence at stake.** Abstract: 'Random sparse graphs that were never evolved do so as well, and five such proxies cannot separate the released Picbreeder networks themselves from rewirings of their own parts. These proxies hence do not identify the property for which the Picbreeder networks are known, and whether a search without people produces it remains open.' Section 7, positive control: 'The proxies do not identify those networks, and hence the comparisons of this section say nothing about selection in either direction.'

**Why it matters.** All of Section 7 rests on a null result from three networks. This is not a repeat of hypothesis 2 of 20 December. My simulation of that design (three networks, 60 rewirings each, Fisher's method) detects a shift of one null SD in every network in 14% of repetitions, and in 2% at Holm's first step. Its estimates also lean the other way. The signed composite, which I computed after the fact from the stored units, puts the skull, the butterfly and the apple at the 88th, 82nd and 97th percentile of their own rewirings (+0.77, +0.54, +1.01; Fisher p = 0.16). A referee can fairly say that the abstract reads missing evidence as evidence of absence. Thousands of human-bred networks are now public, with the paper that the manuscript already cites as earle2026vlmpicbreeder (arXiv:2605.23908; Hugging Face dataset picbreeder-vlm/picbreeder-vlm-archive).

**Design.** Sample: 150 networks from the human archive (9,375 pictures by its web index, with parents and machine-written captions), 10 to 40 hidden nodes, picture not constant at 112 pixels, the three released networks excluded, one network per founding root of the lineage. If fewer than 150 families qualify, take up to three per family and flip signs by family. Each network gets five rewirings of its own parts; rewirings that draw a constant picture are redrawn. Audit settings are those of the stored control (112 pixels, 16 sweeps, no twins). Pipeline check: the three released networks, sent through the new code, must return their stored values, and 20 imported networks must match the archive's published thumbnails. Negative control: one rewiring per network, treated as the network and compared with the other four, must give an interval around zero. Secondary analyses: each proxy alone (Holm over five); the composite without symmetry energy; the composite adjusted for the symmetry of the picture; directed modularity Q on the whole archive, against own rewirings and against graphs grown from the published parent as in Huizinga et al. (milliseconds per graph); and, on 50 networks, the share of weights with a localized sweep and the straightness of sweeps in CLIP space, where the three released networks stand at the 43rd, 80th and 97th and at the 100th, 40th and 100th percentile of their rewirings. Optional arm: 100 networks from the same archive's runs in which every selection was random, to separate human choice from Picbreeder's own growth process.

**Primary outcome.** Mean over networks of (composite of the network minus mean composite of its five rewirings). Each proxy is divided by the pooled within-network SD of the rewirings, signed toward reuse, and averaged with equal weight. Two-sided sign-flip test over networks with 100,000 random sign vectors, and a paired-t 95% interval.

**Prediction.** Positive, +0.3 to +0.8. The basis is the three stored values, mean +0.77. I expect shrinkage because those three were published as striking cases. Without symmetry energy the three give +0.60, +0.21 and +0.78, so I expect +0.2 to +0.5 there.

**Kill criterion.** Refuted if the upper 95% limit lies below +0.20, about a third of the composite's null SD. Confirmed if the interval lies above zero. If it lies above zero only when symmetry energy is included, the result concerns symmetric pictures and is reported as that.

**Power.** Null SD of the composite 0.66, 0.60 and 0.60 for the three networks; SD of the three own scores 0.24 (outputs/paper1/picbreeder_positive_control/units/{skull,butterfly,apple}/*.json). With 150 networks and five rewirings the standard error is 0.055 and the smallest effect detectable with 80% power is 0.16. If real networks vary twice as much as rewirings it is 0.29. The predicted effect exceeds the first figure and, at its low end, just reaches the second. For a single proxy the detectable shift is 0.25 null SD at 0.05 and 0.31 at Holm's first step. If the true effect is zero, the upper limit falls below +0.20 with probability about 0.95.

**Cost.** 900 audits at 8.1 s, the stored time per graph of the butterfly's size (6.5 s at the skull's, 14.6 s at the apple's; audit.wall_s in the same units) = 2.0 h on 8 threads. The CLIP sweeps on 50 networks add 300 graphs at 9.2 s = 46 min (1,407 s for 153 genomes in the stored sweep stage). The optional arm adds 400 audits = 0.9 h. Total 2.8 h, or 3.7 h with the optional arm. The download is 18.5 MB (genomes 16.4 MB, metadata 2.1 MB), plus a few MB for the random-selection runs.

**Code status.** Exists: scripts/run_picbreeder_positive_control.py (LEVEL_AUDIT line 83; GENOMES fixed to three zips, line 75); matched_marginal_random_genome (src/efe_picbreeder/cppn/picbreeder_import.py:335), whose zero biases are right for Picbreeder networks; load_picbreeder_zip (:91) and picbreeder_graph_to_genome (:218); audit_genome_against_twins (src/efe_picbreeder/diagnostics/selector_ufr.py:356). To write: a reader for the archive's JSON, which must undo the exporter's rescaling of the x, y and d links (128/127, and 128/127 times 1.4/sqrt 2 for d); a sampler by founding root; the composite analysis with a Monte Carlo sign-flip, since src/efe_picbreeder/stats.py:20 stops exact enumeration at 20 pairs.

**If confirmed.** The two abstract sentences are withdrawn. The proxies do register human breeding once each network is compared with its own parts, and the earlier null came from having three networks. Section 7 is rewritten so that evolved, drift and random networks are scored by their excess over their own rewirings, the paper gains the validated measure that its Discussion calls missing, and V5 becomes worth running.

**If refuted.** The objection that three networks are too few disappears. The paper can state, with an interval from 150 human-bred networks, that these proxies add less than a third of a null SD over rewired parts. That is a stronger methodological result than the present one, and V5 is not run with these proxies.

**Confounds.** Rewiring changes the picture as well as the wiring, so symmetry or simplicity of published pictures can enter every proxy; hence the composite without symmetry energy and the adjustment. Networks of one family are related. Published networks are the ones people chose to publish. Picbreeder's mutation rates differ from ours, and only the random-selection arm separates that from human choice.

**Depends on.** The author's permission for the download, and the archive's terms: its interim licence file allows research and non-commercial use with attribution, forbids redistribution of the genomes, and says that final terms are pending, so the rights holders should be asked before publication. I read web pages and file listings only. The genome file has not been downloaded or opened, so the number of networks that pass the size filter is unverified.

### V2. The forgetting test with adequate power: human-bred against novelty-bred networks

**Claim.** Under cyclic fine-tuning, human-bred networks gain a larger advantage over dense twins of the same picture than networks bred by the novelty selector do.

**Sentence at stake.** Section 7, Forgetting: 'The interval is wide, however, and an advantage of up to 4.5 times is not excluded', and '... so that the data do not show that the heroes lack what the Picbreeder networks have.' Discussion: 'For our evolved networks the published protocol shows no advantage, but its interval admits one of up to 4.5 times.' Abstract: '... whether a search without people produces it remains open.'

**Why it matters.** This is the only measure in the paper that the released networks pass: all three forget less than their twins, by factors of 2.3, 2.7 and 5.0. It is therefore the only one that can now answer the paper's question about networks, and it fails for want of networks. The stored run of hypothesis 13 had seven heroes and three released networks and could not compare the groups. The new run changes the sample, the function basis and the contrast. It also removes the problem of twins that miss the picture, since the GELU twins of this protocol fit six of seven hero pictures at 43.7 to 63.7 dB.

**Design.** Two groups of 36. Human-bred: networks from V1's archive with at most 35 hidden nodes and a first-tier task. Novelty-bred: RFF-BLR with elite copies barred, evolved for 200 generations on configs/picbreeder_exact_rff.yaml so that activations, color map and coordinates match, one network per fresh seed (outside dev5 and fresh10), namely the winner nearest in size to a human-bred partner that has a first-tier task. Each network and one GELU twin (eight layers of 64) go through thirty cycles at 112 pixels with the registered task rule, learning rate and thresholds. Fit condition fixed in advance: twin R2 of at least 0.95 and at least 90% of targets reached by both, with the unfiltered test beside it; the old 38 dB condition excluded two of the three released networks. Manipulation check: the human-bred group alone must beat its twins. Negative control: ten human-bred networks are also trained toward an arbitrary painted change in the same box, for which Lehman and Stanley report no protection. The novelty-bred half can run first and needs no download. Optional third group: networks from the archive's random-selection runs.

**Primary outcome.** Difference between the two group means of log10(twin's held-out error divided by the graph's held-out error), with a two-sided permutation test over group labels (100,000 draws) and a Welch 95% interval.

**Prediction.** +0.35 to +0.55, i.e., a factor of 2.2 to 3.5 in favor of the human-bred networks. The three released networks average +0.50 (0.36, 0.43, 0.70) and the seven heroes -0.05. I allow for shrinkage because the three are well-known cases.

**Kill criterion.** Refuted if the 95% interval includes zero and its upper limit lies below 0.49, the mean advantage of the three released networks (a factor of 3.1). If the human-bred group alone does not exclude zero, the test is not validated beyond three networks and nothing is said about the novelty-bred group. For the novelty-bred group alone, a lower limit above zero is the positive result, and an upper limit below 0.30 (a factor of two) is an informative null.

**Power.** SD of the log10 ratio: 0.76 over seven heroes, 0.57 over nine random graphs, 0.18 over the three released networks (outputs/paper1/cyclic_forgetting/units/forget/{evolved,random,picbreeder}/*.json). With 0.57 for the human-bred group and 0.76 for the novelty-bred group, 36 networks each give a standard error of 0.158 and a detectable difference of 0.44; power is 0.93 at 0.55, 0.87 at 0.50 and about 0.69 at 0.40, so the lower end of the prediction is below the detectable size. The interval for novelty-bred networks shrinks from a factor of 5 either way to a factor of 1.8. If the groups do not differ, the upper limit falls below 0.49 with probability about 0.87.

**Cost.** Single-thread times from wall_s in the same files. Human-bred, by the skull and the butterfly: graph 379 to 1,284 s, twin with its training 1,285 to 1,781 s. Novelty-bred, by the heroes: graph 497 s (1,000 s allowed for larger graphs), twin 1,464 s. Together 48 h of single-thread work, or 6.6 h on 8 workers at the stored efficiency of 91%. The arbitrary-target control adds about 0.7 h, 48 evolution runs of 84 s add 1.1 h, and the sweep screening at 9.2 s per candidate about 0.5 h. Total about 9 h, one night. The novelty-bred half alone takes about 5 h.

**Code status.** scripts/run_cyclic_forgetting.py holds the protocol but accepts only the three zips and the ten heroes (lines 93 to 97); stage_sweeps (:192), select_task (:291) and stage_forget (:364) need a group read from a genome file, and its registered fit filter (R2 0.99 and 38 dB) needs the new floor as an option. The core exists: SparseGraphModel, train_gelu_twin and run_cyclic_finetuning (src/efe_picbreeder/diagnostics/cyclic_forgetting.py:238, :386, :485). Evolution needs one new entry in ARMS of scripts/run_shift_penalty_control.py:100, which bars copies and stores every winner's genome. To write as well: the arbitrary-target control and the group test.

**If confirmed.** The last clause of the abstract is answered for this selector and budget: a novelty search without people does not give its networks the resistance to forgetting that human-bred networks show, and the paper states the bound.

**If refuted.** If both groups beat their twins, the paper gains its strongest positive result: networks bred without people forget less than trained twins, as human-bred ones do. If neither does, the advantage of the three released networks does not generalize to human-bred networks, which bears directly on the claim of Lehman and Stanley and removes the last measure that passed a positive control.

**Confounds.** The preset does not reproduce Picbreeder: it adds tanh, trains biases and has its own mutation rates, so a difference is not attributable to people alone without the random-selection group. The task rule keeps networks with a localized weight (three of three released, six of ten heroes at the first tier), and the result holds for such networks. There is one twin per network; twin seeds varied by 0.02 to 0.12 in log10 for the released three. Pictures differ between groups, which is why each network is compared with its own twin.

**Depends on.** The human-bred half needs the archive (permission as in V1). The novelty-bred half needs nothing. Independent of V1's outcome.

### V3. The score ablation with elite copies barred

**Claim.** With elite copies barred from selection, removing the novelty score still narrows the archive of the full system.

**Sentence at stake.** Section 5, score ablation: 'The arms have not been rerun with copies barred, and until they are, the size of the remaining effect is provisional.' Also 'The score is thus a trade of objectness for spread' and '... no independent critic was applied to these archives.'

**Why it matters.** This is the one place where the paper credits its score with an effect inside the full system, and the paper itself calls the size provisional. The no-score archives hold 394 repeated rows on average against 17.5, so the stored contrast is partly a contrast in how often copies are chosen. Barring the copies already changed the verdict in the comparison with nearest-neighbor novelty, and a referee will ask whether it does so here.

**Design.** Run scripts/run_phase10_ablation.py with --bar-elite-copies into a new folder: the ten stored seeds, 200 generations, population 48, 64 concepts, CLIP ViT-B/32, HSV, and the script's three arms (no score, one view, full). Before any run, score the niche leaders of the 30 stored archives with the held-out critic on ViT-B/16; their genomes are in the final checkpoints. Manipulation checks: no copy among the winners, a positive count of barred copies in every run summary, and repeated rows in the no-score arm close to the 17.5 of the full system. Optional fourth arm: nearest-neighbor novelty with the shift penalty in place of the score, which asks whether the system needs this score or any novelty score.

**Primary outcome.** Paired difference, full minus no score, in archive spacing (mean log nearest-neighbor distance in DINOv2 space among distinct winners); exact two-sided sign-flip test on ten seeds (floor 0.002) with a paired-t interval. Secondary family of four under Holm (floor 0.008): DINOv2 rank among distinct images, share of the final population with a positive margin, mean margin on the four held-out views, and mean margin of the held-out critic on ViT-B/16.

**Prediction.** Spacing ratio 1.1 to 1.3 with the same sign on all ten seeds. From the stored archives, with repeated rows removed, I get a log difference of 0.238 [0.182, 0.295], a ratio of 1.27, on 10/10 seeds (the text gives 1.29). I expect somewhat less, because each copy chosen by the no-score arm also took another parent's place. The nearest-neighbor arm should fall within 5% of the full system.

**Kill criterion.** Refuted if the 95% interval of the ratio includes 1; an upper limit below 1.10 is then an informative null, which a true ratio of 1 gives with probability about 0.94. The nearest-neighbor arm counts as equivalent if the 90% interval of its ratio lies within 0.95 to 1.05.

**Power.** SD of the paired log difference 0.079 (computed from outputs/paper1/phase10_ablation_10seed/*/seed_*/checkpoints/gen_0199.pt), so the detectable ratio is 1.07 and the predicted one exceeds it. The SD for full against one view is 0.032, which gives a 90% half-width of 0.019 for a nearest-neighbor arm that behaves alike. Final positive share: stored difference -0.163, SD 0.123, detectable 0.109. Held-out critic: paired SD 0.004 to 0.005 for archive means (outputs/paper1/phase12_cascading_10seed_heldout/summary.json), detectable about 0.004, whereas the stored loss on the search's own encoder is 0.0022; a null on the critic would therefore be weak evidence.

**Cost.** Stored times per run are 239 s (no score), 220 s (one view) and 318 s (full), plus about 30 s of evaluation each (phase10_ablation_10seed/summary.json): 10 x 867 s = 2.4 h on 8 threads. The optional arm adds 1.0 h. Scoring the stored leaders (about 1,070 leaders, four views, 22 views per second in the cascading rescoring) takes about 4 min.

**Code status.** Ready for the three arms. The switch was added on 21 December and is uncommitted: BranchingEvolutionRunner(bar_elite_copies=...) at src/efe_picbreeder/engine/branching_archive.py:752, _bar_copies at :963, the flag at scripts/run_phase10_ablation.py:1984, tests in tests/test_branching_clone_bar.py. I read it, and it does what the paper needs: both score terms are standardized over the candidates that are not copies, and copies get minus infinity. CloneBarredObserver (src/efe_picbreeder/observer/clone_bar.py:16) would have done nothing here, because this runner never calls observer.score. Limits: a run resumed from a checkpoint loses the copy flags for one generation, since Genome.to_dict does not store them, so runs must not be resumed midway; and the script has no option to choose arms. To write: a critic pass over these archives, modeled on scripts/score_cascading_heldout.py, and the optional arm (the observer is fixed at src/efe_picbreeder/observer/semantic_efe.py:576).

**If confirmed.** The word 'provisional' goes, and the paper can state by what factor the score widens the archive for a reason other than the choice of copies. If the nearest-neighbor arm is equivalent, the sentence is about novelty in general, in line with Section 4.

**If refuted.** The headline of the ablation is withdrawn. The score's part in the full system was then to keep copies out of the parent pool, which a one-line rule does as well, and the shift penalty remains the only ingredient of the selector with a measured effect of its own.

**Confounds.** The ten seeds are the development seeds of this ablation. The margins come from the search's own encoder, hence the critic. Barring copies changes the effective number of candidates per generation, so the perplexity of selection is reported for every arm.

**Depends on.** Nothing, so it can run first. The critic's values are easier to read after V4.

### V4. Calibrating the held-out critic on human-bred pictures

**Claim.** On human-bred Picbreeder pictures whose caption names one of the 64 concepts, the held-out critic's margin for that concept is positive on average.

**Sentence at stake.** Discussion: 'This critic was not calibrated on the images of Picbreeder, so that its zero may be misplaced, but it does show that the claim has no support independent of the optimized encoder.' Appendix on bursts: 'Nor has the critic been calibrated on CPPN images that people recognize, for which the released Picbreeder skull, butterfly and apple would be the natural test.' Abstract: '... a critic held out from it resolves no gain from refinement.'

**Why it matters.** The critic carries the paper's negative result on recognizability: 4.6 and 3.9 of 64 concepts in the two archives, 12 of 50 bursts and 15 of 50 direct searches above zero. If it also puts recognizable human-bred pictures below zero, those counts mean nothing. There is already one warning: the cascading 'eye' that the author calls clear in the gallery caption scores -0.027 on this critic.

**Design.** Step 1, without any download: the released skull, butterfly and apple at 112 pixels, with the critic's four templates, eight negatives and four view offsets, on ViT-B/16 and ViT-B/32. Negatives are five wrong labels for each picture and the 60 stored rewirings of each network. Step 2: archive pictures whose caption contains the noun of a concept, with the word list and synonyms fixed first. Negatives are the same pictures under other concepts' labels and pictures whose caption names none of the 64. Manipulation check: right labels must be separated from wrong ones with an area under the curve above 0.8; otherwise the critic cannot read CPPN pictures at all. Output: the margin that 5% of wrongly labeled pictures exceed, and the stored counts restated at that threshold.

**Primary outcome.** Mean over concepts with at least ten pictures of the concept's mean margin on ViT-B/16, tested against zero by a two-sided sign-flip over concepts (exact up to 20 concepts, otherwise 100,000 random sign vectors), with a t interval.

**Prediction.** Between 0 and +0.02, with all three released pictures positive. I hold this weakly, since no stored value bears on it directly. The 1,338 niche leaders of our own runs average -0.030, and their best concepts, heart and sword, reach +0.007 and +0.004.

**Kill criterion.** Refuted if the 95% interval lies below zero. The zero is then misplaced, and every count of concepts 'above zero' is restated at the calibrated threshold or withdrawn. If the interval includes zero and lies within 0.01 of it, zero is an acceptable threshold and is reported as such.

**Power.** SD over pictures 0.022 to 0.024, and between-concept SD of mean margins 0.013 over the 48 concepts with at least ten leaders (per_niche entries of outputs/paper1/phase12_cascading_10seed_heldout/summary.json). With 20 concepts the detectable mean is about 0.009. Our own leaders lie 0.030 below zero, so a displacement of the size at issue would be seen. The number of concepts with ten captioned pictures is unknown until the file is opened: the first 455 captions, read on a web page, include about a dozen skulls and dozens of faces and eyes, and no butterfly or apple.

**Cost.** Step 1: a few hundred images, under 2 min. Step 2: at most 9,375 pictures x 4 views = 37,500 views, 28 min on ViT-B/16 at the stored 22 views per second (242 s for 1,338 leaders on 4 threads), and less on ViT-B/32. Restating stored counts needs no new embeddings. Total about 45 min.

**Code status.** HeldOutDetailCritic.score_images (src/efe_picbreeder/diagnostics/heldout_critic.py:111) accepts any concept string, and load_picbreeder_zip (src/efe_picbreeder/cppn/picbreeder_import.py:91) reads the three released networks. To write: a short script for step 1; for step 2, V1's importer, the caption rule and the threshold.

**If confirmed.** The caveat goes from the Discussion and the appendix, and the negative result becomes firm: the critic passes pictures that people bred and rejects ours.

**If refuted.** The counts are restated relative to human-bred pictures. If our leaders then lie close to them, the sentence that the claim has 'no support independent of the optimized encoder' must be withdrawn.

**Confounds.** The captions were written by a language model and may share CLIP's errors; only the names of the three released networks come from people, and V6 supplies more. Both critics belong to the CLIP family, which may have seen Picbreeder pictures in training.

**Depends on.** Step 1 depends on nothing and should run before everything else on this list. Step 2 needs V1's download and importer.

### V5. Selection against drift, scored as excess over each network's own rewirings

**Claim.** Networks bred by the novelty selector exceed rewirings of their own parts on V1's composite by more than drift networks of the same size do.

**Sentence at stake.** Section 7, factorial: 'By the decision rule fixed in advance, the attribution to selection or to growth is unresolved at ten seeds.' Closing subsection: 'The registered question, whether selection or growth produces that property, remains unresolved.'

**Why it matters.** This is the question the section was registered to answer, and the stored factorial cannot answer it. Its two groups differ in connections (random graphs of the two groups' sizes already differ, 0.713 against 0.788 in novel-map fraction), elite copies could be selected, and its measures had passed no positive control.

**Design.** 48 fresh seeds and two arms, RFF-BLR and drift, with copies barred in both and the same mutation settings, population 48, 12 parents and 200 generations. From each run take the three winners nearest to 23 hidden nodes and 74 connections, matched on both counts. Compare each with three rewirings of its own parts that carry the biases along. Positive control: 100 networks from the archive's random-selection runs against V1's human-bred networks, which the measure should separate. Manipulation checks: no copy among winners in either arm; selection perplexity at its maximum under drift; spacing and late returns differ between the arms.

**Primary outcome.** Per-seed difference, selector minus drift, in the mean excess composite; two-sided sign-flip over 48 seeds with 100,000 random sign vectors, and a paired-t 95% interval.

**Prediction.** About +0.5, weakly held. In the stored factorial the same contrast, taken against size-matched random graphs, is +0.53 (6/10 seeds, p = 0.21; computed after the fact). Half of that would not be surprising.

**Kill criterion.** Refuted if the upper 95% limit lies below +0.5. Confirmed if the interval lies above zero. Any other outcome is reported as unresolved with its interval.

**Power.** SD of the per-seed contrast 1.255 (ten seeds, records in outputs/paper1/selection_growth_factorial/summary.json, in units of the SD of one random graph). At 48 seeds the standard error is 0.181 and the detectable effect 0.51, against 1.11 at ten seeds. Power is 0.82 if the stored estimate is right and about 0.3 if the truth is half of it. If the truth is zero, the upper limit falls below +0.5 with probability 0.77.

**Cost.** Evolution 48 x (84 + 72) s = 2.1 h (stored means of the barred RFF-BLR runs in knn_clone_control_10seed and of the drift cell in the factorial). Audits 48 x 2 x 3 x 4 = 1,152 at about 5.5 s (stored 4.9 to 5.4 s) = 1.8 h. Positive control 400 audits at 8.1 s = 0.9 h. Total 4.8 h on 8 threads.

**Code status.** scripts/run_selection_growth_factorial.py has both cells (CELL_CONFIG, line 59) but does not do what is needed: copies are eligible, match_genomes_by_size (src/efe_picbreeder/diagnostics/selector_ufr.py:189) matches hidden nodes only, and the audited graphs are not stored. The bar would do nothing in the drift cell, because boltzmann_select sets every logit to zero when mode is 'uniform' (src/efe_picbreeder/cppn/selection.py, from line 91) and so ignores scores of minus infinity; the drift arm must use mode 'boltzmann' with beta 0, where the code keeps barred candidates at minus infinity. matched_marginal_random_genome sets every bias to zero (picbreeder_import.py:404 to 409), which is wrong for our networks, so it needs an option that moves biases with their nodes. To write: these three changes and the analysis.

**If confirmed.** Section 7 gains the positive result it was registered to look for: selection for novelty, without people, raises factored structure above what drift gives at the same size.

**If refuted.** The paper can say that selection for novelty adds less than half a null SD over drift, by a measure that does register human breeding. The registered question is then answered with a bound.

**Confounds.** Selection for spread in DINOv2 space may act on the composite through the pictures, for example through their symmetry, so the composite without symmetry energy is reported beside it. Networks of equal size come from different generations (drift passes this size at about generation 40 to 64), so age differs between the arms.

**Depends on.** V1 must be confirmed. If V1 fails and the human-bred group passes V2, the drift arm is added to V2 instead: 36 drift networks, about 25 h of single-thread work or 3.4 h on 8 workers.

### V6. Blind naming of the pictures by people

**Claim.** People give the best pictures of the full system a shared name less often than they give one to human-bred pictures chosen by the same rule.

**Sentence at stake.** Discussion: 'Whether it finds images at which people would have stopped is not known, and no person has been asked', and 'Two experiments would decide most of what is left open, and neither needs a new selector: a blind naming of the evolved images by people, ...'

**Why it matters.** Every statement in the paper about recognizability comes from CLIP, and the paper itself names this experiment as one of the two that matter most. No local model can stand in for it: the machine's model cache holds CLIP, DINOv2 and language models but no complete vision-language model, and another CLIP judge would repeat the problem.

**Design.** 250 pictures at 256 pixels, 50 from each of five sources: the human-bred archive (positive control), the full system, cascading with refinement, novelty without the utility, and rewirings of human-bred networks (negative control). Each source is split into ten blocks (runs, or random pools of the same size), and the five pictures with the highest held-out margin in a block are taken, no two with the same concept label. Five raters see the pictures in a random order of their own, without the source or any list of concepts, and write what they see or nothing. A list of synonyms is fixed by someone who does not know the sources. Secondary: agreement with the critic's label, and whether the rater would have saved the picture.

**Primary outcome.** Share of pictures that at least three of five raters give the same name; difference, human-bred minus full system, with a two-sided permutation test that exchanges source labels within blocks, and a 95% interval.

**Prediction.** About 0.45 against 0.13. The second figure comes from the author's own captions, which call 2 of 16 tiles clear in the cascading gallery and 3 of 24 recognizable in the ablation gallery. The first is an assumption; nothing stored bears on it.

**Kill criterion.** Refuted if the interval includes zero and its upper limit lies below 0.25. The study is void unless at least 30% of the human-bred pictures and at most 10% of the rewired ones receive a shared name.

**Power.** There is no per-seed SD, since no person has rated any picture; the variance is binomial. With shares of 0.45 and 0.13 and 50 pictures each, the standard error is 0.085, the detectable difference 0.24 and the power about 0.96. A contrast of 0.17 with 0.10 between two of our own arms would need about 370 pictures each, so comparisons among our arms are descriptive.

**Cost.** 250 judgments from each of five raters; at an assumed ten seconds a picture, about 40 min per rater. Rendering and scoring the pools takes minutes. The real cost is finding raters and settling whether an ethics review or exemption is required.

**Code status.** Nothing exists for the survey. The pictures can be rendered from stored genomes: niche leaders in the checkpoints of phase10_ablation_10seed and phase12_cascading_10seed, novelty winners in shift_penalty_control_10seed/runs/*/winner_genomes.json.gz. To write: the selection script with the critic, a rating page with a random order per rater, and the scoring.

**If confirmed.** 'Not known' becomes a measured gap: a search of this kind reaches nameable pictures at a stated fraction of the rate at which people did. This is the comparison that the title question asks for.

**If refuted.** The paper gains its most interesting result on pictures: a search without people reaches pictures that people can name about as often as those that people bred, and the critic's negative verdict is overruled by the judges it stands for.

**Confounds.** Choosing the best pictures by a CLIP critic favors what CLIP likes in every source, hence equal pool sizes. Raters may know Picbreeder. Symmetric pictures invite 'face' and 'mask', so the shares are also reported without those names.

**Depends on.** V4, because the critic chooses the pictures, and V1's download for the human-bred ones, since three released pictures are too few.

### V7. Whether the shift penalty costs object-like pictures

**Claim.** The shift penalty changes the share of winners that CLIP places nearer an object prompt than every texture prompt by less than half a percentage point.

**Sentence at stake.** Section 4, shift penalty: 'Whether pixel-scale texture is diversity worth having is a judgment about images that these numbers cannot make.' Discussion: 'Whether what it removes is noise, or detail that is worth keeping, is a question about pictures that none of the measures used here can answer.'

**Why it matters.** The penalty is the one part of the selector that the paper shows to change what is selected, and the paper cannot say whether the change is for the better. CLIP took no part in these runs, and the genomes of all 24,000 winners per arm are stored, so the question costs almost no new evolution.

**Design.** Stored winners of four arms of shift_penalty_control_10seed: RFF-BLR and nearest-neighbor novelty, each with and without the penalty, copies barred, ten seeds, 2,400 winners per run. Render each as the selector saw it and anti-aliased at four times the resolution, embed with CLIP ViT-B/32, and score with the utility's 24 object and 6 texture prompts. Positive control, already stored: the objectness utility raises this share by 8.4 points (3.1 to 11.5%, SD 2.0, 10/10 seeds; semantic_emergence_10seed_f64). New arm: drift with copies barred on the ten seeds, the floor that these shares lack. Secondary: mean margin, and mean similarity to the object prompts alone.

**Primary outcome.** Per-seed effect of the penalty on the positive share in anti-aliased renders, averaged over the two selectors; 90% paired-t interval against bounds of plus and minus 0.5 points (two one-sided tests at 0.05), with the exact two-sided sign-flip test against zero beside it.

**Prediction.** No difference. In the lineage logs the share is 0.1% or less at the smallest shift variances, 2.2% at intermediate ones and about 1% at the largest. Weighting these shares by the shift variances of the stored final populations gives 1.57% for nearest-neighbor novelty without the penalty, 1.55% with it, and 1.61% for RFF-BLR. The mean margin should be about 0.001 higher with the penalty.

**Kill criterion.** Confirmed if the 90% interval lies within plus and minus 0.5 points. Refuted if the estimate exceeds 0.5 points in either direction with sign-flip p below 0.05. Otherwise unresolved.

**Power.** SD over seeds of the share 0.46 points around a mean of 1.40% (outputs/paper1/lineage_logging_10seed/runs/*/lineage_log.pt), hence 0.65 for a difference between independent arms and 0.46 for the average over two selectors. The 90% half-width is 0.27 points, a true zero is declared equivalent with probability 0.89, and the smallest detectable effect is 0.41 points. The SD of the mean margin is 0.0011, so the detectable margin difference is 0.001, about the size predicted.

**Cost.** 96,000 genomes. Anti-aliased rendering costs about 14 ms each (anti-aliased runs take 240 s against 105 s for 9,600 candidates): 22 min. 192,000 CLIP embeddings at about 200 per second (logged runs take 113 s against 68 s for 9,600): 16 min. Drift arm 10 x 72 s = 12 min. About one hour on 8 threads.

**Code status.** compute_broad_pragmatic_utility and CLIPSemanticScorer exist (src/efe_picbreeder/diagnostics/semantic_emergence.py:130 and :263), as does SupersampledRenderer (src/efe_picbreeder/cppn/supersample.py), and scripts/analyze_shift_penalty_control.py already renders these genomes a second time. To write: one scoring script, and one drift entry in ARMS (scripts/run_shift_penalty_control.py:100) with mode 'boltzmann' and beta 0, for the reason given under V5.

**If confirmed.** The two sentences are replaced by a finding: the detail that the penalty removes is not where an outside model sees objects, so what the paper presents as a trade costs 3% of spacing and no object-like pictures.

**If refuted.** A higher share without the penalty means that it removes pictures worth having, and the paper must say so. A higher share with it makes the penalty an aid to recognizability, which would be a use for it that novelty search lacks.

**Confounds.** The texture prompts penalize fine texture by construction, so part of any gain from the penalty is circular; similarity to the object prompts alone is reported for that reason. The share is near 1.5%, and CLIP's zero is uncalibrated (V4). The stored shares behind the prediction come from runs with the penalty on and copies eligible.

**Depends on.** Nothing. It is easier to read after V4.

### Judged not worth testing

- {"idea": "Longer runs or larger budgets, to find where the closed-form selector overtakes nearest-neighbor novelty.", "why": "The stored timings already answer it. At 2,400 archived images nearest-neighbor scoring takes 4.1 ms of a 187 ms generation and grows by 0.42 ms per 1,000 images; RFF-BLR scoring takes 10.5 ms of 328 ms (knn_clone_control_10seed/runs/*/metrics.jsonl). The lines cross near 17,000 images, about 1,400 generations, and the gain there is a few percent of a generation. The random features saturate from generation 85, so a longer run can only widen the selector's deficit. The nearest-neighbor archive in the code is also a reservoir capped at 10,000 images (src/efe_picbreeder/config.py:137), which would confound any run beyond 833 generations. Put these numbers in the Discussion in place of 'may matter in much longer runs'."}
- {"idea": "The exact Gaussian process against nearest-neighbor novelty with the penalty, as a rescue of the Bayesian form.", "why": "The ten stored seeds give a spacing difference of +0.022 [0.005, 0.039] (8/10, uncorrected p = 0.023), with nothing in median distance (p = 0.42) or rank (p = 0.29). The two also select with different pressure (12.3 against 7.1 effective candidates). More seeds would establish a 2% difference that no reader needs."}
- {"idea": "Modularity of the wiring as the validating measure on the three released networks, or as a test of selection in our own runs.", "why": "The SD of Q over rewirings of the three networks is 0.011 to 0.028, so the published median excess of 0.0039 would need about 60 to 440 human-bred networks. In our own runs the between-seed SD of the excess is 0.019, which means about 184 seeds. On the public archive it costs almost nothing, so it is a secondary measure in V1 and no experiment of its own."}
- {"idea": "The perturbation score of Do et al. on the released networks against their rewirings.", "why": "The score asks whether a perturbed picture keeps its subject, and a rewired network has no subject to keep, so the pictures would decide the outcome and the wiring would not. It also needs a vision-language model that is not on the machine. The nearest name-free statistic already stored, the identity of the picture under single-weight sweeps, puts the skull, the butterfly and the apple at the 3rd, 17th and 43rd percentile of their rewirings, the wrong side."}
- {"idea": "More sweeps scored along CLIP attribute directions.", "why": "Selectivity is 0.24 in all four groups, and the share of a sweep that the 24 directions explain is 0.05 to 0.06, against 0.047 for a random direction (docs/sweeps-and-cyclic-forgetting_2026-12-21.md). The instrument does not read these pictures. Only localization and path straightness lean toward the released networks, and both are secondary measures in V1."}
- {"idea": "More seeds for selection against drift on the old proxies.", "why": "The stored difference in the live novel-map fraction is 0.041 with an SD of 0.099, which needs about 47 seeds, and the answer could not be interpreted, because the proxy has passed no positive control. V1 comes first."}
- {"idea": "Better-fitted twins at the evolved architecture, or longer training, for the novel-map tables.", "why": "The gap does not depend on fit: for RFF-BLR it stays between -0.25 and -0.31 whatever R2 is demanded of the twins, from no limit to 0.99 (twin_fit/summary.json), and most of the difference in maps follows the number of units. Where a twin must draw the picture, in the forgetting test, the GELU network already fits six of seven heroes at 43.7 to 63.7 dB, and V2 uses it."}
- {"idea": "Second-order fitting (Levenberg-Marquardt) of sparse twins at the evolved topology.", "why": "It would separate wiring from weights as the source of an advantage, but no advantage of our evolved networks has been shown. It becomes a good follow-up if V2 finds one."}
- {"idea": "Repeating the selector comparison on the unused fresh10 seeds.", "why": "The differences that the paper claims there are at least 2.8 paired SD, and its main conclusion is a null against nearest-neighbor novelty. A repeat would cost hours and change no sentence. The new runs of V2 and V5 use fresh seeds."}
- {"idea": "A pressure-matched flat arm for cascading, scored by the held-out critic.", "why": "On that critic the stored difference is +0.0020 with an SD of 0.0111, which needs about 255 seeds. The section should shrink; it does not deserve another run."}
- {"idea": "The pre-seeding asymmetry (16 trivial images given to one selector and not to the other).", "why": "It concerns 16 of about 2,400 archived points and could at most move a comparison that the paper already reports as a null. State it in the methods."}
- {"idea": "Forgetting of a graph against its own rewirings, without twins.", "why": "Tasks and pictures differ between a network and its rewirings, and the errors spread over two orders of magnitude: 0.0003, 0.0032 and 0.049 for three rewirings of the skull, against 0.0041 for the skull itself. Ratios to a twin of the same picture, as in V2, avoid this."}

### Corrections to the brief, some of which concern the papers

- The supply of human-bred networks is not limited to three. The archive released with Earle et al. 2026 (Hugging Face, picbreeder-vlm/picbreeder-vlm-archive) lists 9,375 human Picbreeder pictures with genomes, parents and machine captions, plus three runs of the same engine with random selection. I read web pages and file listings only and downloaded nothing. Its interim licence forbids redistribution of the genomes, and final terms are pending. The sentence in Section 7, 'because three such networks were released', needs a qualification even if nothing is run.
- The abstract's inference from the positive control is too strong as it stands, whatever V1 finds. The design has 14% power for a one-SD shift in every network and 2% at Holm's first step, and a signed composite of the same five proxies puts the three networks at the 82nd to 97th percentile of their rewirings (after the fact, Fisher p = 0.16). 'Did not separate, in a test of three networks' is supported; 'cannot separate' is not.
- The bar on elite copies is not one control. CloneBarredObserver, used in scripts/run_knn_clone_control.py, works only with EvolutionRunner. The branching runner now has its own switch (src/efe_picbreeder/engine/branching_archive.py:752 and :963), added on 21 December and uncommitted; only scripts/run_phase10_ablation.py passes it on, and the three-regime and cascading scripts do not. Neither version acts when the selection mode is 'uniform', because src/efe_picbreeder/cppn/selection.py (from line 91) then ignores the scores, so a drift arm with the bar must use mode 'boltzmann' with beta 0.
- The missing run of the score ablation with copies barred now needs no new code for its three arms. No output folder with the bar existed at 20:09 on 21 December.
- scripts/run_selection_growth_factorial.py has the drift and novelty cells, but it cannot simply be rerun with more seeds: elite copies are eligible, networks are matched on hidden nodes only, and the audited graphs are not stored.
- 'A thirty-cycle fine-tuning run about 4 to 5 min' is wall time per run with eight runs in parallel. Single-threaded, a run takes 497 s for a hero graph, 1,464 s for its twin with training, and 8,311 s for the apple (wall_s in cyclic_forgetting/units/forget). The stored stage was 31.7 h of single-thread work in 4.3 h of wall time.
- 'A 120-generation selector run about 2 min' is too slow for the present code: 200-generation runs with copies barred take 48 s (nearest-neighbor novelty) to 95 s (exact Gaussian process) on 8 threads. The brief's time for a score-ablation arm (4 to 5 min) is about right: 220 to 318 s plus 30 s of evaluation.
- matched_marginal_random_genome (src/efe_picbreeder/cppn/picbreeder_import.py:335) sets every bias to zero. That is correct for Picbreeder networks and wrong for the networks evolved here, whose hidden and output nodes carry biases.
- Modularity cannot be validated 'first on the released networks' if that means the three: the published excess is about a fifth of an SD of Q over rewirings of one such network, or less in the smaller ones. It needs the archive.
- The nearest-neighbor archive is a reservoir capped at 10,000 images (src/efe_picbreeder/config.py:137), so 'keeps the same complete record of the past' holds for the runs in the paper and not beyond 833 generations.
- The critic's zero is already in doubt from stored data: the cascading 'eye' that the author calls clear in the gallery caption scores -0.027 on the held-out critic. The Discussion could cite this now.
- src/efe_picbreeder/stats.py:20 limits the exact sign-flip test to 20 pairs. V1 and V5 need a Monte Carlo version, whose smallest p value with 100,000 draws is about 0.00001.
- My read-only scripts for the numbers above are kept outside the repository. Nothing in the repository or the vault was changed, and no experiment was run.

## Across the papers

### X1. Does splitting every shared unit make a network forget more?

**Claim.** Replacing each shared hidden unit of a network by one private copy per consumer, which leaves the image unchanged and encodes every reused feature in several disconnected places, raises the held-out error of cyclic fine-tuning by at least a factor of 2.3 over the same network with equally many added parameters that duplicate nothing.

**Sentence at stake.** Paper 1, Discussion (a09_discussion.tex:11): 'The functional test of Lehman (2026) does not have this defect, since under our version of their protocol the three released networks do forget less than their twins.' It also bears on the paragraph on cyclic fine-tuning in Section 7 (a08_networks.tex:125), which reads the factors 2.3, 2.7 and 5.0 of the released networks as a sign that the protocol works.

**Why it matters.** Fracture is defined as encoding one regularity redundantly in several disconnected places (Kumar et al., 'Questioning Representational Optimism in Deep Learning: The Fractured Entangled Representation Hypothesis', arXiv:2505.11581, excerpts read; Lehman and Stanley, 'Unified Factored Representations Resist Catastrophic Forgetting', arXiv:2611.11020, pp. 1 to 34 read). I found nobody who produced that state on purpose, with the function held fixed, and then measured forgetting. The closest control, in the second paper, adds spare units with near-zero output weights. That changes capacity and leaves every reused feature encoded once. The paper has no function-identical network with duplicated units and no rewired network. Other evidence points the opposite way: wide networks forget less (Mirzadeh et al., 'Wide Neural Networks Forget Less Catastrophically', arXiv:2110.11526; Guha and Lakshman, 'On the Diminishing Returns of Width for Continual Learning', arXiv:2403.06398; abstracts only), and trained copies of hidden units beside frozen originals nearly remove forgetting (Adila et al., 'Grow, Don't Overwrite: Fine-tuning Without Forgetting', arXiv:2603.08647, method and main results read). The test destroys the property by construction and asks whether the one measure that has separated the released networks from trained ones notices.

**Design.** Networks (37): the skull, butterfly and apple; the six heroes with a suitable task (42, 137, 256, 512, 2027, 6067); 18 random graphs; 10 rewirings of the skull. Tasks: the stored selection rule, restricted to sweeps whose weight reaches the output by at least two paths, because only those exercise a shared unit. Of the 153 stored graphs, 110 have such a sweep at tier 2 or better. Arms: (A) the original graph, for description. (B) Split: every hidden unit gets one private copy per outgoing connection, with incoming weights and bias copied and the outgoing weight kept. The skull goes from 18 hidden units and 59 connections to 37 and 120, the butterfly from 28/109 to 80/324, the apple from 77/265 to 216/891, the ten heroes to 32 to 50 units. (C) Factorized control: every connection weight is written as a product of trainable factors that start at (w, 1, ...), as many as give C the trainable parameters of B. This equals identity nodes in series and duplicates nothing. (D) Dose, secondary: full unrolling where the tree has fewer than 400 units (skull 207). Held equal: picture, targets, rectangle, optimizer, thirty cycles, stopping loss 0.003, so that adaptation is matched by the protocol. Manipulation checks: starting images equal within 1e-4 in every pixel; the best single weight of B reproduces less than half of the target change that one weight of A produces. Positive control: the trained twins of the released networks (stored), against which the same protocol resolves factors of 2.3 to 5.0. A first-order prediction from the tangent kernels of B and C at the start is written down before training.

**Primary outcome.** Mean over the 37 networks of log10(F_B / F_C), where F is the held-out pixel error averaged over thirty cycles. Two-sided sign-flip test with 10^6 random flips, paired-t 95% interval.

**Prediction.** The published account predicts a ratio of at least 2.3, the smallest factor by which a released network beats its twins here (2.9 to 12 in the source). I expect that to fail, with a ratio between 0.7 and 1.5. To first order each private copy follows the gradient of its own consumer, so the same change inside the rectangle needs less movement, and the width results agree. My confidence in this direction is only about 60%, because the source finds that spare units raise forgetting steadily.

**Kill criterion.** Refuted if the upper 95% limit of the ratio is below 2.3. Supported if p < 0.05, the ratio is above one and its interval reaches 2.3. If the 90% interval lies between 1/1.5 and 1.5, the protocol is declared blind to fracture. Anything else is reported as undecided. The run does not count if the starting images differ, or if the shares of targets reaching the stopping loss differ between B and C by more than 10 points.

**Power.** Upper bound for the spread, from outputs/paper1/cyclic_forgetting/units/forget/*/*.json (val_mse_per_cycle): the log10 ratio of twin to graph has SD 0.57 over nine random graphs and 0.76 over seven heroes. Lower bound: between twin seeds the SD is 0.02, 0.12 and 0.10. With 37 networks the detectable factor at 80% power is 1.9 (SD 0.57) or 2.3 (SD 0.76), and the 95% interval has a half-width of 0.19, a factor of 1.55, at SD 0.57. The predicted 2.3 to 5.0 exceeds the detectable effect, or equals it in the worst case. The floor of the test is about 1e-6.

**Cost.** The 28 stored thirty-cycle graph runs took a median of 10.4 and a mean of 22.6 min each, single-threaded with eight at once (finetune_wall_s; skull 6.3, butterfly 21.4, apple 138.5, heroes 8.3 and random graphs 7.5 on average). The time per iteration grows roughly with the number of hidden units, so the split graphs take two to three times as long. Total about 1,700 CPU-minutes, i.e. 3.5 h on eight workers. The split apple alone needs about 6.5 h on one thread, which sets the wall time at about 6.5 h. Ten cycles use 37% of the iterations and rank the stored runs almost identically (Spearman 0.97), but the released networks' advantage grows with cycles, so thirty are kept. As with every run below, the author's go-ahead is needed first.

**Code status.** Exists: SparseGraphModel trains any Genome (src/efe_picbreeder/diagnostics/cyclic_forgetting.py:238), run_cyclic_finetuning (:485), select_sweep_task (:200); sweeps of all 153 graphs are stored. scripts/run_cyclic_forgetting.py:419 always queues a trained twin beside the graph, so a graph-only switch is needed. To write: the split operation on Genome (about 40 lines), a subclass with factorized edge weights (20), the two-path filter in the task rule (15), the arm loop and analysis (60), small tests. The exact test in src/efe_picbreeder/stats.py stops at n = 20 (MAX_EXACT_N), so a random-flip version is needed.

**If confirmed.** The functional test registers fracture itself. Paper 1 can then keep its sentence with a reason, and the null for its evolved networks becomes evidence about their structure.

**If refuted.** Paper 1 can state that the only functional test of the property does not respond when the property is removed by construction, so that the advantage of the released networks over trained ones must have another source (size, depth, activation functions, or the picture). That is a finding of its own about a claim published this November.

**Confounds.** Adam moves each weight by about the learning rate, so a network with more weights changes its image faster; arm C has the same number. The targets come from the original's own weights, which favors the original; a secondary run takes targets from the split network's sweeps. Copies of one consumer still share their inputs after one level of splitting, which arm D addresses. Graphs from one parent are not independent, so results are also given by group.

**Depends on.** Nothing beyond stored sweeps. X3 reuses the split and control operations.

### X2. Do networks grown by NEAT without anybody choosing share what sets the released networks apart?

**Claim.** Wiring grown by unselected NEAT mutations to the size of a released network, and given that network's own weights and activations, forgets at least two times less than a rewiring of the same parts.

**Sentence at stake.** Paper 1, end of Section 7 (a08_networks.tex:131): 'The registered question, whether selection or growth produces that property, remains unresolved.' Also Paper 2, Conclusion (main.tex:1140), which says that an answer 'will require a measure that distinguishes networks by their history and not only by their size'.

**Why it matters.** Earle et al. ('In Search of the Ingredients of Open-Endedness: Replicating Picbreeder with Large Vision-Language Models', GECCO 2026, arXiv:2605.23908; text to Section 5.3 and project page read) leave open how much of the quality of bred networks is owed to NEAT and how much to the choices made. Huizinga et al. ('The Emergence of Canalization and Evolvability in an Open-Ended, Interactive Evolutionary System', DOI 10.1162/artl_a_00263; Sections 2 and 3 read) introduced the suitable null, growth by unselected mutations to the same size, but used it for modularity and hierarchy only (median excess 0.0039 and 0.00018). I found no use of it for forgetting. Stored data show why it is needed here. The released networks are deeper than rewirings of their parts (11, 16 and 33 layers against 8.8, 10.4 and 15.3 on average) and reuse paths more. But the drift cell of Paper 1's factorial, grown with uniformly random parents, shows the same against random graphs of its size: depth 29.6 against 15.4 (difference 14.2 with SD 2.7) and log10 path reuse 4.15 against 2.13 (2.02 with SD 0.29), on 10/10 seeds, p = 0.002. A measure that beats the rewiring null may therefore have detected growth and nothing else.

**Design.** For each released network, 30 rewirings (stored, with sweeps) and 30 neutral growths. A neutral growth starts from the minimal graph, applies add-node and add-connection mutations in random order until the numbers of hidden units and connections match, and then receives the released network's activations and weights in random order, as the rewiring does. Each graph gets one task by the stored rule, the graph arm only, ten cycles, with the same optimizer and stopping loss. The released networks' runs are stored. Manipulation check: the mean depth of the grown graphs lies within 20% of the released network's (11, 16, 33); otherwise the null is unsuitable and nothing is concluded. Evidence that the outcome has range: per unit of requested change, the butterfly and the apple forget 18 and 16 times less than the mean of their three stored rewirings. Secondary: the released networks' ranks among the grown graphs; the stored drift populations against random graphs of their size; regression on rectangle area, requested change and image contrast.

**Primary outcome.** Mean over 90 pairs (30 per released network, paired by draw number) of the log10 ratio, rewired over grown, of normalized forgetting: the held-out error averaged over ten cycles, divided by the mean squared change requested inside the rectangle. Two-sided sign-flip test with 10^6 random flips.

**Prediction.** +0.5, a factor of about 3. Basis: in the stored runs log10 normalized forgetting is -1.33 (SD 0.58) for seven evolved graphs and -0.65 (SD 0.86) for nine random graphs of their sizes. The basis is weak: the paired difference in raw error is -0.64 with SD 1.59 on seven seeds, p = 0.38. Among 60 stored rewirings per network, depth does not predict any of seven stored quantities (rank correlations -0.20 to +0.31).

**Kill criterion.** Refuted if the upper 95% limit of the advantage of grown wiring is below a factor of 2 (0.30). Confirmed if p < 0.05 and the estimate is at least a factor of 2. If it is refuted, and at least two of the three released networks also rank first or second among 31 against both nulls, this is reported as evidence that the breeding history left a functional trace.

**Power.** Within-parent SD of log10 normalized forgetting at ten cycles, from outputs/paper1/cyclic_forgetting/units/forget/rewired/*__graph.json: 1.38 (skull), 0.10 (butterfly), 0.15 (apple), pooled 0.80, from only three graphs each. A pair then has SD 1.13. Ninety pairs detect 0.34, a factor of 2.2, at 80% power, with an interval half-width of 0.24, and the predicted 0.5 exceeds this. The three released networks cannot carry a test alone: the skull lies 0.93 above the mean of its rewirings while the others lie 1.25 and 1.21 below theirs, and more draws would not change that.

**Cost.** 180 ten-cycle runs. Stored thirty-cycle times are 10.9, 38.9 and 63.9 min on average for rewirings of the skull, butterfly and apple, and 6.3, 21.4 and 138.5 for the released graphs, which I use for the grown ones; ten cycles use 37% of the iterations. That is 1,260 plus 1,850 CPU-minutes, 6.5 h on eight workers, plus 14 min for the sweeps of 90 grown graphs (153 graphs took 23.5 min, sweeps_index.json). The wiring comparison alone takes seconds.

**Code status.** The two structural mutations are inside mutate_genome (src/efe_picbreeder/cppn/neat.py:57 and :87), which mixes them with weight mutations; the default cap of 256 connections is below the apple's 265. The minimal graph is create_initial_genome (src/efe_picbreeder/cppn/genome.py:282). matched_marginal_random_genome (src/efe_picbreeder/cppn/picbreeder_import.py:335), which I read, keeps activations, weights, zero biases and both counts, and does not match depth. To write: a growth loop to exact counts that reuses its assignment of parts (about 60 lines), the graph-only switch of X1, a depth and path-reuse function (30 lines).

**If confirmed.** Paper 1 can replace 'remains unresolved' for this measure: growth by unselected mutation is enough for the wiring and for low forgetting, and no selector, human or not, is needed. Paper 2's request for a measure of history is then answered in part, since the measure would register growth.

**If refuted.** Grown wiring does not protect. If the butterfly and the apple also stay outside the grown graphs, this would be the first evidence in the program that the breeding left a functional trace, and forgetting becomes a candidate for the measure both papers ask for.

**Confounds.** Pictures and tasks differ between graphs, hence the normalization and the regression. Assigning weights at random removes the weight structure that growth creates (a new unit starts with an incoming weight of one); the stored drift populations keep it and are the secondary check. Picbreeder's true mutation rates are only partly known, so the order of the two mutations is varied. Some rewirings reach the stopping loss on few targets (minimum share 0.10), so the shares are reported and compared.

**Depends on.** The graph-only switch and the random-flip test of X1. Independent of X1's outcome.

### X3. Three gates that a measure of factored structure should pass

**Claim.** None of eleven inexpensive measures separates the three released networks both from rewirings of their own parts and from neutral growth, and also moves toward less reuse when shared units are split.

**Sentence at stake.** Paper 1, Discussion (a09_discussion.tex:11): 'A positive control must therefore come first in any future test, i.e., the measure must separate the released networks from such rewirings before it is applied to anything else', and the next sentence, which names modularity and the perturbation score as two candidates.

**Why it matters.** This would turn the paper's negative result into a protocol with a small benchmark: three released networks, 180 rewirings, 180 neutral growths and 28 pairs of split and control networks. The gate in the text is too weak, since grown networks pass it (X2). It also misses direction. The paper's main proxy, the share of novel maps, falls when units are duplicated: from the stored counts a split skull would score 14/37 = 0.38 in place of 14/18 = 0.78, the butterfly 26/80 = 0.33 for 0.93, the apple 55/216 = 0.25 for 0.71. A network fractured on purpose would look the most factored of all. The score of Do et al. ('Compositionality Emerges in a Narrow Depth-Connectivity Regime: Architecture Constraints and Solution Manifolds', arXiv:2606.19941, pp. 1 to 30 read) gives the released networks 0.57 to 0.86 with neither null, and should also rise under splitting, because a private copy reaches fewer consumers. Such nulls changed conclusions elsewhere: Heap et al., 'Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers' (ICLR 2026, abstract and conclusion read); Joshi et al., 'Who Guards the Guardians? The Challenges of Evaluating Identifiability of Learned Representations' (arXiv:2602.24278, pp. 1 to 10 read), who test metrics on constructed encoders, duplicated codes included.

**Design.** Measures: the five proxies of Paper 1's table (two novel-map shares, hidden symmetry energy, column-sweep straightness and jitter); from single-weight sweeps the straightness and selectivity in CLIP, the share of localized sweeps, and the share of weights whose change by 0.5 leaves the CLIP embedding nearly unchanged, as a stand-in for the perturbation score; modularity Q; path reuse. Gate A: released networks against 60 rewirings each. Gate B: against 60 neutral growths each with the same parts. Gate C: split minus factorized control (arms B and C of X1) for the 28 networks with stored tasks. The direction of less reuse is fixed by the arrows of the paper's table and written down for the other measures beforehand. Positive control of the protocol: a synthetic measure that counts function-identical units must pass gate C. Already seen, to be disclosed: the proxies and the attribute sweeps fail gate A (Paper 1), and path reuse passes it on 30 rewirings. I did not compute Q for the released networks. Forgetting is judged by X1 and X2 and stays outside the family.

**Primary outcome.** The number of measures that pass all three gates. Gates A and B: two-sided Monte Carlo p per network, combined over the three by Fisher's method, Holm over eleven. Gate C: two-sided sign-flip test over 28 networks, Holm over eleven, in the direction of less reuse.

**Prediction.** Zero. The novel-map shares fail gate C by arithmetic, path reuse should fail gate B because drift-grown networks have it, and localization of sweeps is the most likely survivor (the released networks' median rectangle covers 0.50 of the picture against 0.69 for their rewirings, at the 30th, 17th and 13th percentile).

**Kill criterion.** Refuted if one measure passes all three gates after correction. That measure is then applied, unchanged, to the ten heroes and their random graphs.

**Power.** With 60 draws the smallest combined p is 0.0022, or 0.025 after Holm over eleven, so the gates can be passed. With the 30 stored draws the floor is 0.012, or 0.13, and they cannot; 60 are therefore needed. Null spreads that I measured on stored graphs: Q has SD 0.022, 0.015 and 0.010 among 30 rewirings of the skull, butterfly and apple; depth has SD 1.2, 1.7 and 1.7 layers and log10 path reuse 0.15, 0.20 and 0.15. The apple's path reuse, 5.01 against a maximum of 2.05, shows what a separation looks like. Gate C has 28 pairs and no difficulty with floors.

**Cost.** 9.8 s per graph for the proxies (360 graphs in 59 min on eight threads, docs/picbreeder-positive-control_2026-12-20.md) and 9.2 s for the sweeps (153 graphs in 23.5 min). 180 grown graphs, 56 split and control graphs and 90 further sweeps of rewirings come to about 1.5 h. The wiring measures take seconds.

**Code status.** Proxies: audit_genome_against_twins with num_twins = 0 (src/efe_picbreeder/diagnostics/selector_ufr.py:356). Sweeps: stage_sweeps (scripts/run_cyclic_forgetting.py:192), which stores embeddings for changes from -1 to 1 in steps that include 0.5. Rewirings: picbreeder_import.py:335. Missing: the growth null of X2, the split and control graphs of X1 (for the audits the control must be built with identity nodes), a directed modularity score (about 50 lines; the bipartite one in Paper 2's shared_concept_router.py:1865 is a different quantity), and a script that applies the gates (100 lines).

**If confirmed.** Paper 1 can say that no inexpensive measure in use identifies the property, and state the three gates that a future one has to pass, with a benchmark on which to try it. The sentence that proposes the single gate is replaced.

**If refuted.** The program gains its validated measure, and both papers can ask their original question again on stored networks at almost no cost.

**Confounds.** Three released networks are all there are in the repository, so gates A and B test these three and not Picbreeder. The CLIP stand-in is not the published score, which uses a vision-language judge that is not available on this machine. Pictures of rewired and grown graphs differ from the originals, and measures that read activation maps respond to the picture, which gate C, with identical pictures, excludes.

**Depends on.** The split operation of X1 and the growth generator of X2, not their outcomes.

### X4. Is it the dictionary, or only the number of directions?

**Claim.** Confining an edit to a random 64-dimensional subspace changes the output on the untouched skill by no more than twice as much as confinement to the 64 recruited SAE atoms, at an accuracy at most two points lower.

**Sentence at stake.** Merged draft, abstract: 'with the router held fixed, a span of 64 directions lowers the change on untouched skills about fivefold on every seed of both models, without a loss of accuracy. Whether a random subspace would do the same was not tested.' Also Suite C1 (m08_suite_c1.tex:76): 'it does not show that atoms of a sparse autoencoder are needed for it.'

**Why it matters.** This is the only positive finding of the draft, and a referee will ask for this control first. The null is the one Paper 1 used on networks, the object's own parts rearranged, here atoms recruited for another task. Results elsewhere are divided. Dictionaries with random frozen directions come close to trained ones in causal editing (Korznikov et al., 'Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?', arXiv:2602.14111, excerpts read). For anchoring, random and principal directions of equal rank come within about 0.1 to 5 points of forgetting of an SAE geometry (Faber et al., 'Sparse Autoencoders Can Induce Local Geometry for Mitigating Catastrophic Forgetting', arXiv:2610.22439, Section 5.4 read). At matched norm a dense vector projected on the SAE span does as well as or better than ablating the features (Luo, 'When Are Sparse Feature Interventions Actually Localized? Matched Evaluation for SAE-Based Safety Control', arXiv:2607.10226, abstract and one table read). Against this, a random subspace of the same size could not learn the tasks in 'Learning Only What Valid Adapters Can Express: Subspace-Constrained Adaptation Against Fine-Tuning Poisoning' (arXiv:2607.05300, Section 4.7 read). I found no paper that compares hard confinement of an edit to recruited atoms with a random subspace of the same size.

**Design.** Six arms at m = 64, with the same router, training, steps and seeds: (1) recruited atoms; (2) unconfined edit of rank 4; (3) random orthonormal subspace, redrawn for every seed; (4) atoms recruited for the task three places later, without those the two tasks share, filled up from the next ranks; (5) the first 64 principal components of the task's training activations; (6) unconfined edit whose norm copies that of arm 1. Five seeds, both models, edit norm recorded for every arm. The trained modules are evaluated twice on the prompts of the base skill T0: behind the router, as in the draft, and with the gate forced open for each of the six tasks in turn. The second evaluation is needed because 88 to 97% of the change on T0 in the stored runs of arms 1 and 2 comes from the edits of two tasks, T5 and T6, so that five seeds repeat almost the same two cases. Positive control: arm 1 against arm 2 must reproduce the stored factors of 4.8 and 5.3 behind the router.

**Primary outcome.** Log ratio, random over recruited, of the KL on T0 prompts with the gate forced open, averaged over seeds, for the 12 units of six tasks by two models. Exact two-sided sign-flip test (floor 0.0005) and paired-t interval. Accuracy is the fixed side condition.

**Prediction.** A ratio between 0.6 and 1.8, with accuracy one to three points lower. Basis: among recruited arms the KL grows with the number of atoms (log-log slope 0.80 to 0.98 per seed on Gemma-3-1B, 0.53 to 0.58 on Gemma-2-2B), while a second dictionary of equal size changes it by a factor of 1.77 on Gemma-2-2B (0.499 against 0.282 at m = 256). The number of directions thus appears to matter more than their choice. The accuracy condition is the more likely one to fail.

**Kill criterion.** Refuted if the 95% interval of the ratio lies above 2, or if the 95% interval of the accuracy difference lies below -2 points, since a subspace that does not learn protects nothing. Supported if the 90% interval of the ratio lies within 0.5 to 2 and the accuracy interval excludes a loss of 2 points. If arm 6 matches arm 1, the span is reported as a way to make a small edit.

**Power.** From outputs/paper4/p4_gemma3_1b/runs/c1_seed_*.json and p4_gemma2_2b/runs/c1_seed_*.json: by seed the log ratio of arm 1 to arm 2 has SD 0.214 and 0.081, which detects factors of 1.43 and 1.14 but cannot go below p = 0.0625 at five seeds and says nothing about other tasks. By task, the stored increments of arm 2 over arm 1 have ratios of 1.5 to 12.0 in the eight units above 0.001 nats, geometric mean 4.1, SD of the log 0.80. Twelve units detect a factor of 2.0 at 80% power, and the 90% half-width is a factor of 1.5. The effect at stake, about 5, exceeds both. The paired accuracy difference has SD 0.81 and 1.39 points, so ten pairs give a half-width of 0.8 points.

**Cost.** Stored times per arm and seed are 2.4 to 2.6 min (Gemma-3-1B) and 3.0 min (Gemma-2-2B) from wall_time_s. Six arms by five seeds by two models take 165 min, plus up to 100 min of set-up and evaluation, together about 4.4 h. The runner has no arm filter; without one, all 15 arms are repeated and the cost is about 10 h.

**Code status.** Written and never run: the random-subspace arm (llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:2738-2783, switch random_subspace_m at :462) with a Haar-random orthonormal basis (dynamic_sae_graft.py:239), and the norm-matched arm (kv_residual_graft.py:281), which copies the edit norm token by token. I read both. They do what the draft needs after two changes: the preset uses m = 256 and not 64 (:486), and the random basis is the same for every training seed (:2747). with_router (dynamic_sae_graft.py:355) allows re-evaluation without retraining. To write: a gate that always selects a given task (25 lines), arms 4 and 5 (50), an arm filter (20), norm recording at m = 64.

**If confirmed.** The abstract becomes: confinement to any 64 directions lowers the side effect about fivefold, and the dictionary contributes nothing that was detected. That is a cleaner and more general claim than the present one.

**If refuted.** The draft gains its missing positive result, that recruited atoms protect the untouched skill or learn the task better than equally many random directions. Arms 4 and 5 show whether the right atoms, any atoms, or the main directions of the activations are needed.

**Confounds.** SAE atoms have unit norm but are not orthogonal, while the random basis is, so equal coefficients give different norms; hence arm 6 and the recorded norms. Forcing the gate open leaves the regime of training, so the routed value is reported beside it. The order of tasks is fixed, which matters less here because earlier modules are frozen.

**Depends on.** Nothing. If another proposer covers the random subspace, the parts to keep from here are the twelve task units and arm 4.

### X5. Do the novelty observers of Track 2A do better than a random number?

**Claim.** With the utility term and everything else unchanged, a random number in place of the novelty score fills at least as many valid niches as the frozen-whitening observer.

**Sentence at stake.** Paper 2, Discussion (main.tex:1122): 'What the search adds to mere sampling has not been measured', and Section 6 (main.tex:718): 'H1 is refuted ... The raw observer also fills more niches, by 19.2.'

**Why it matters.** The paper compares five observers with each other and none with chance, so the raw observer's lead has no explanation. Stored data suggest one. The paper's execution of 18 December and an earlier one of 10 December agree on every seed for the other four arms, but the raw arm differs on two of five seeds (niches 69 and 66, 58 and 61). Its candidates lie so close together (mean cosine 0.996) that small numerical differences may decide the order, and its lead may be that of a nearly random choice. Recent work supports the control. In Earle et al. (arXiv:2605.23908, Table 1 read) fully random choices reach the coverage of the vision-language agents (visual 0.612 against 0.614, semantic 0.692 against 0.696) and fall behind in recall. Gideoni et al. ('Simple Baselines are Competitive with Code Evolution', arXiv:2602.16805, abstract, Section 3 and first table read) find sampling without selection equal to or better than an evolutionary system on four and six of nine problems. Gurkan et al. ('Mutation Without Variation: Convergence Dynamics in LLM-Driven Program Evolution', arXiv:2606.05408, abstract) predict the opposite, since chains of language-model mutations without selection collapse. I found no such control for novelty search on language-model embeddings.

**Design.** Two new arms: (1) random novelty, a fresh uniform number per candidate, standardized and drawn as the other scores are, with the utility term kept; (2) uniform parents, with both terms removed. Comparison arms: frozen whitening and raw. Ten seeds from the existing preset (42, 137, 256, 512, 1024, 2048, 3141, 4096, 5555, 7777); the first five are stored for the comparison arms. Held equal: 150 generations of 48 texts, 12 parents, two elites, mutation, archive rule, likelihood filter, five-view audit. Manipulation checks: the parents' rank under the frozen novelty score is uniform in arm 1; its revisit rate stays far below the 0.82 of the arm without a novelty term, so that it does not collapse onto the utility. Positive control: the rubric judge, which narrows the archive on every seed, shows that the outcome can register an observer's effect.

**Primary outcome.** Number of valid niches, random novelty minus frozen whitening, paired by seed. Exact two-sided sign-flip test over ten seeds (floor 0.002), paired-t interval.

**Prediction.** +5 to +20 niches, i.e. 45 to 60 against 40, and within ten of the raw observer (59). Basis: the behavior of the raw arm above and the equal coverage of random choice in Earle et al. The arm without a novelty term, at 22.8 niches, shows that utility alone narrows the archive, so any added noise should broaden it.

**Kill criterion.** Refuted if the upper 95% limit of the difference is below zero; the frozen observer then adds breadth beyond chance. Secondary, fixed in advance: the raw observer counts as equivalent to chance if the 90% interval of raw minus random lies within 10 niches.

**Power.** From llm_efe_picbreeder/outputs/paper2/phase2_observer_l8/runs/*_seed*.json (occupied_valid_niches), the execution that the paper prints: the paired difference to frozen whitening has SD 7.1 (raw), 5.7 (k-NN), 6.0 (rubric) and 14.9 (online whitening). Ten seeds detect 7.1 niches at SD 7.1, with a 90% half-width of 4.1. The middle of the predicted range exceeds this, its lower end does not.

**Cost.** Stored run times are 6.9 min (frozen) and 5.4 min (raw) per seed. Twenty runs of the new arms at about 6 min and five further seeds of the two comparison arms come to about 3 h.

**Code status.** Neither arm exists. Observers are built in llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py:870 (build_observer_for_regime), and parents are drawn in select_batch_parents (:697), whose branch for the rubric judge already ranks by an arbitrary score with the same Boltzmann draw and utility term; a random score can use it (about 20 lines). The preset configs/phase2_observer_ablation_10seed.yaml exists and was not run.

**If confirmed.** Paper 2 can answer its own question: the breadth of these archives comes from the mutations and the archive rule, and the observers compared do not improve on chance. H1 is then closed, whatever whitening does.

**If refuted.** The paper gains the baseline that is missing under every row of its observer table, and with it a first positive statement about the search.

**Confounds.** The filter, the archive and the branching from rare niches also select, so the result concerns the novelty score and not selection as such; the uniform-parent arm goes one step further. Valid niches depend on the curated bank and on the audit. Elite copies can be chosen again in every arm, so the share of repeated parents is reported.

**Depends on.** Nothing.

### X6. Does an encoder that took no part in the search name the images, once it has been shown to name the released ones?

**Claim.** In a forced choice among the 64 names of the niche list, CLIP ViT-B/16, which took no part in the search, picks the filed name first for at least a quarter of the niches of a Cascading archive.

**Sentence at stake.** Paper 1, Discussion (a09_discussion.tex:9): 'This critic was not calibrated on the images of Picbreeder, so that its zero may be misplaced, but it does show that the claim has no support independent of the optimized encoder.' Also the Introduction (a01_abstract_intro.tex:19), which says that evidence for recognizability independent of that encoder is missing.

**Why it matters.** The present held-out critic credits 4.6 of 42 niches, but its threshold is set by eight generic prompts and has never been tried on a picture that people recognize. A forced choice has no such zero and a known chance level of 1/64. The three released pictures, which people named, are the calibration that the text says is missing, and their names (skull, butterfly, apple) are all in the list. This is the inexpensive step before a naming study with people, and it uses the networks of one half of the paper to repair the measurement in the other.

**Design.** Stored archives, ten seeds, no new evolution: Cascading, flat branching and flat with matched injection. For every niche elite, the similarities to all 64 names under CLIP ViT-B/16 with the held-out templates and four sub-pixel views. Gate: ViT-B/16 must rank the right name first for at least two of the three released pictures and within the first three for the third; otherwise the critic is unfit and no conclusion is drawn. Nulls: labels permuted within each archive, and the 90 stored rewirings of the released networks, which show how often pictures that nobody bred receive one of the names with an equal margin. Secondary: the same after removing each name's mean similarity, since the held-out critic already favors 'sword' and 'heart' (13 and 11 of its 85 credits), and the contrast between arms.

**Primary outcome.** Per seed, the share of niches of the Cascading archive whose filed name ranks first, minus the share expected under permuted labels. Exact two-sided sign-flip test over ten seeds (floor 0.002); the claim is judged by the 95% interval of the share.

**Prediction.** Between 15 and 35%. Basis: 11% of the niches (4.6 of 42.1) pass the stricter critic, which requires the name to beat eight generic prompts. There is no stored value for a forced choice, so the range is a guess informed by one number.

**Kill criterion.** Refuted if the upper 95% limit of the share is below 0.25. If it is below 0.10, 'recognizable' is withdrawn for these archives. If the gate fails, only that failure is reported.

**Power.** From outputs/paper1/phase12_cascading_10seed_heldout/summary.json: the number of niches credited by the held-out critic has SD 1.43 (Cascading) and 1.45 (flat) over ten seeds, and 2.11 for the paired difference. Ten seeds then detect an excess of 1.4 niches over the 0.7 expected by chance, with a half-width of 1.0 niche, 2.4 points of the share. The claimed quarter is about 10 niches, far above that. The contrast between arms resolves 2.1 niches and is secondary.

**Cost.** The earlier rescoring of the same 30 archives with this encoder took 242 s (wall_time_s in that file). With 93 further pictures and 64 names, under 10 min.

**Code status.** HeldOutDetailCritic.score_images (src/efe_picbreeder/diagnostics/heldout_critic.py:111) scores only the filed name; the loop over all names has to be written (about 30 lines). Archives load through archive_from_checkpoint (scripts/score_cascading_heldout.py:55), the released networks through src/efe_picbreeder/cppn/picbreeder_import.py, and the names are in src/efe_picbreeder/observer/semantic_efe.py (from line 111). ViT-B/16 is in the local cache. A gate and permutation script is needed (60 lines).

**If confirmed.** The paper can replace 'has no support independent of the optimized encoder' by a number with a chance level and a calibration, and a naming study with people becomes worth organizing.

**If refuted.** With the gate passed, the paper can say that a critic which names the bred pictures does not name the evolved ones, which is stronger than the present null and settles the wording of the title and section heads.

**Confounds.** ViT-B/16 and the ViT-B/32 that guided the search come from the same family and training data, so agreement is weaker evidence than disagreement; no other image-text model is in the cache. The released pictures may occur in CLIP's training data. An archive that spreads over more names has harder niches, so the number of niches is reported beside the share.

**Depends on.** Nothing.

### Judged not worth testing

- {"idea": "Modularity Q of the three released networks as the deciding measure, as Paper 1's Discussion suggests", "why": "The published excess over grown networks is 0.0039 (Huizinga et al. 2018), while Q varies with SD 0.022, 0.015 and 0.010 among 30 stored rewirings of the skull, butterfly and apple. Detecting such an excess at SD 0.015 needs about 116 networks, and three exist here. It is worth one row of X3, not an experiment."}
- {"idea": "Running the perturbation score of Do et al. with a vision-language judge", "why": "No usable judge is on this machine. The score credits weights whose change does nothing visible, and it should rise when units are duplicated. The stored CLIP stand-in already leans the wrong way: retention of the picture's identity is 0.962 for the released networks and 0.976 for their rewirings (3rd, 17th and 43rd percentile)."}
- {"idea": "Testing whether the graphs forget less only because they have few trainable weights, by restricting the trained twin to as many", "why": "Stored runs answer it for size alone. Sixteen heroes and random graphs with 68 to 95 trainable weights have no advantage over twins with 29,120: mean log10 ratios of -0.05 (SD 0.76) and -0.06 (SD 0.57)."}
- {"idea": "More twin seeds or longer twin training to tighten the cyclic comparison of Paper 1", "why": "Twin seeds differ by 0.02 to 0.12 in log10 and networks by 0.57 to 0.76. Only more networks narrow the interval, and three of the ten heroes have no admissible task at all."}
- {"idea": "Scoring the 263,596 published images with genomes of the model-bred Picbreeder (Earle et al. 2026) or the 9,758 human-bred lineages", "why": "Scientifically this is the best extension of X2 and X3, from three networks to thousands. It needs a 35 GB download under a noncommercial license, or a request to the authors, so it lies outside the existing data and is the author's decision. X1 to X3 should come first, because without a validated measure thousands of networks would only make a wrong answer precise."}
- {"idea": "The random-subspace control at its preset size of 256", "why": "At 256 atoms the span has no resolved advantage on Gemma-3-1B (0.696 against 0.746 nats), so there is nothing for the control to explain. The claim is made at 64."}
- {"idea": "A further novelty score, or tuning the present one until it beats nearest-neighbor novelty", "why": "Paper 1 has already shown that the shift penalty removes the difference, and its last paragraph says that the open questions need no new selector. X5 asks the prior question, whether any observer beats chance."}
- {"idea": "H3 of Paper 2 at the registered budget", "why": "The margin stands at 0.94 in both modes and cannot exceed one, so a longer run has almost no room to show a gain, whatever it costs."}

### Corrections to the brief, some of which concern the papers

- Paper 1's Discussion says that the functional test 'does not have this defect'. The defect in question is failure to separate the released networks from rewirings of their own parts, but the evidence given is a comparison with trained twins. In the stored runs the skull's error lies among those of its three rewirings (0.0041 against 0.0003, 0.0032 and 0.049), and the seven rewired graphs with a working twin beat it in 4 of 7 cases (log10 advantage +0.14, SD 0.46, docs/sweeps-and-cyclic-forgetting_2026-12-21.md). Only the butterfly and the apple forget less than their rewirings, with three draws each. The sentence should be made conditional now, before any run.
- The rewiring null is not matched in depth: the apple has 33 layers and its rewirings 15.3 on average. Paper 1's own drift-grown networks are equally deep for their size (29.6 against 15.4 layers in random graphs that I drew with the factorial's generator at the same counts, 10/10 seeds). Beating the rewirings is therefore necessary but not sufficient, and the text presents it as the gate.
- The share of novel maps moves the wrong way when units are duplicated: from stored counts a skull with split units would score 0.38 in place of 0.78. This follows by arithmetic, needs no run, and can go into Paper 1 as it stands.
- In 11 of the 28 stored cyclic fine-tuning tasks the swept weight reaches the output by a single path, so the target exercises no shared unit. The skull's task and those of heroes 42, 137 and 1024 are among them. The text does not say this.
- In the merged draft 88 to 97% of the change on the untouched skill comes from the edits of two of the six tasks, T5 and T6, for the 64-atom span and the unconfined edit on both models (t0_forget_kl by step in the c1_seed files). 'On every seed of both models' therefore repeats nearly the same two cases, and the unit of replication for this claim should be the task.
- The random-subspace code in Suite C1 does not yet do what the draft needs. Its preset size is 256 and the claim is at 64, its random basis is identical for all training seeds (p4_runner_core.py:2747), and the runner can select a suite but not an arm, so using it unchanged repeats all 15 arms.
- A thirty-cycle fine-tuning run takes 4 to 5 min only for the smallest graphs. The 28 stored graph runs have a median of 10.4 min, a mean of 22.6 and a maximum of 138.5 (apple), and a trained twin with its training typically takes 16 to 37 min.
- scripts/run_cyclic_forgetting.py has no option to run the graph without its twin (line 419), and the exact sign-flip helper stops at 20 pairs (src/efe_picbreeder/stats.py, MAX_EXACT_N), so larger designs need a random-flip version.
- Track 2A has two stored executions. The paper prints outputs/paper2/phase2_observer_l8 and not phase2_observer. Four observers agree on every seed between the two; the raw observer differs on seeds 137 and 512 (niches 69 and 66, 58 and 61). The paper does not mention this sensitivity.
- Larger collections of evolved networks exist outside the repository: a public archive of model-bred Picbreeder images with genomes (dataset of Earle et al., arXiv:2605.23908) and 9,758 human-bred images with lineages held by the authors of arXiv:2505.11581. The program is limited to three released networks by choice of data.
- What I ran: read-only scripts on stored files, each under a minute, kept in the scratch folder. One of them drew size-matched random graphs for the depth comparison above; nothing was trained, no model was loaded, and no file in the repository or the vault was changed. Literature marked 'abstract' or 'excerpts' was not read in full, and an absence of prior work means that my searches up to December 2026 found none.

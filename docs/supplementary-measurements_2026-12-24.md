# Supplementary measurements, reading rules fixed on 2026-12-24

These measurements fill gaps in the three manuscripts that stored results cannot fill. The rules below were written before any of the outcomes existed. Every script prints its checks before the outcome. None of the measurements changes a registered verdict; each section names the statement it can change. References of the form main.tex:N give the line of the manuscript at the date above.

Scheduled: Paper 1, encoder drift and random parents; Paper 2, transfer, token swaps, Track 3, the constant sweeps of Track 2B, rounding of the rotary frequencies; Papers 3 and 4, conditional steering, loader properties, radius-only control. Prepared and not scheduled: Paper 1, shift sensitivity of the offspring selector and the exact kernel over 1,000 generations; Paper 2, random sentences at the number of distinct texts, and the rubric judge with its rubric.

## Paper 1: drift that is not the edit itself

**Purpose.** The forgetting probe of the selection-versus-growth factorial fine-tunes a network toward an edit of the right half of its picture and reports the DINOv2 drift of the whole picture. A network that learns the edit and forgets nothing drifts as well. This measurement separates the two parts.

**What was known when the rules were written.** Known were the stored whole-picture drifts and errors, the same comparisons without the networks whose fine-tuning failed, and a trial of the script on 17 networks of seed 42 at one thread with a pixel encoder, in which many runs at 3e-3 did not return their stored values. No drift outside the edit had been measured with DINOv2 for a network of the stored run. Three other runs of the factorial at 1e-4 store this quantity after all 150 steps: the HSV run and the one-parent run, which finished on this day, and the RGB run, which was still going and measures the same networks as this one. The decision rules date from the morning, before the first of the three had finished. The later changes to this text (the absolute tolerance in check 2, the number of threads, and this paragraph) leave them as they were and were made without looking at those values. The values of the RGB run after 150 steps at 1e-4 may be known before this measurement starts. The primary reading does not use them.

**What is run.** `scripts/repeat_factorial_forgetting.py` rebuilds the audited networks of the stored RGB factorial (ten seeds, all cells) from checkpoints, from the seeds of the random graphs, by replaying the evolution with random parents, and from the genomes stored by the later run at 1e-4. Each network is fine-tuned as in its audit (150 steps, eight threads) at the stored rate 3e-3 and at 1e-4. Two drifts are measured: that of the whole picture, and that of the picture in which the edited half has its starting pixels again ("drift outside the edit"). Both are also measured where the error inside the mask has fallen to 0.75 and to 0.5 of its start. The drift of the target picture itself is recorded for comparison. The seed is the unit.

**Checks, printed before the outcome.**
1. Every rebuilt network equals its audit in hidden nodes, connections, layer widths and spread of the picture. A network of the later run that does not is left out; any other stops the script.
2. At 3e-3 at least 90% of the networks return their stored error inside the mask, held-out error and whole-picture drift within 1%, where a drift may also differ by 1e-4 in absolute terms. The others are named and stay in, since diverging runs are not equally frequent in all cells.
3. Runs that end at a share have the held-out error of the full run at that step (difference at most 1e-6).
4. The two printed contrasts of the whole-picture drift come back: the same side of p = 0.05, and the same direction where p is at most 0.05.

If only check 2 fails, the measurement is read as a second run of the same probe, and each reading says so. If check 3 or 4 fails, no reading is valid as it stands.

**Primary reading: the two printed contrasts in the drift outside the edit.** They are RFF-BLR genomes against genomes of random parents, and RFF-BLR genomes against random graphs of their sizes. A contrast is read only if both sides have networks on all ten seeds.
- If the exact two-sided sign-flip test at 3e-3 over all networks gives p > 0.05, no difference in forgetting is shown.
- A difference in forgetting counts as shown only if p is at most 0.05 there and the direction is the same in three further versions: at 3e-3 without the networks whose fine-tuning failed; at 1e-4 at the share 0.75, over the seeds that reach it; and at 1e-4 at the share 0.75 with networks that never reach it ranked last.
- Otherwise the contrast is undecided.

**Second reading: the part of the edit, for each cell and rate.** The ratio of the drift outside the edit to the whole-picture drift is formed from the means of each seed and averaged geometrically over seeds, with a 95% t interval. If the upper limit lies below 0.5, most of the reported drift is the edit. If the lower limit lies above 0.5, most of it is change outside the mask. Otherwise it is undecided.

**Described only.** The share 0.5, the held-out pixel error, all other contrasts, and the drift of the target picture. The script also repeats the stored comparisons without the networks whose stored final error is no lower than their starting error, now with all RFF-BLR genomes checked if the later run supplies them. No correction for multiple tests is made for any of these, and none of them counts as shown.

**What it can change.** The drift sentences of Paper 1 on the factorial (main.tex:612): RFF-BLR against random parents, 0.207 against 0.211 (p = 0.93), and without failed networks 0.204 against 0.129 (p = 0.12); and RFF-BLR against random graphs of its sizes, 0.207 against 0.100 (p = 0.004). If the second contrast is not shown outside the edit, the text may call it a difference in drift but not in forgetting. The described comparison of the stored errors can replace the statement that 31 RFF-BLR genomes cannot be checked, together with the numbers that depend on it. The measurement does not cover the drift row of the hero table or the comparison of the selectors (0.32 against 0.16). If most of the drift is the edit in the cells measured here, those statements have to carry the same reservation, but they are not refuted by it.

## Paper 1: archives and selectors

**Random parents with one-parent crossover.** Ten seeds, paired with `rff_blr_clones_barred`, copies barred in both. The outcome is the ratio of nearest-neighbor spacing among 1,500 distinct winners, RFF-BLR over random parents, with the exact two-sided sign-flip test and a paired t interval. If the interval lies above 1, the advantage over chance also holds against networks of about the same size. If it contains 1, the stored 1.20 is not shown to hold at equal size. If it lies below 1, random choice spaces its archive more widely at equal size. Late revisits, archive rank and network size are described beside the stored two-parent runs (217 late revisits, rank 53.4, 64 nodes) without a rule. The tests are descriptive and not corrected.

**Shift sensitivity of the offspring selector.** The stored evaluation of each final population is repeated and must agree with the stored values within 1e-4 (relative or absolute); otherwise the measurement is not used until the difference is explained. The comparison of the full score and of the novelty-only score with the clone-barred RFF-BLR and nearest-neighbor runs is described with its uncorrected test. It is not part of the registered family of eight, and no conclusion of the paper changes with it.

**Exact kernel over 1,000 generations.** One seed, compared with the stored run, which has 929 repeated winners among 12,000. The two configurations may differ only in `observer.epistemic_kernel` and in the label `diagnostics.output_dir`. With at most 93 repeats (a tenth) the saturation of the random features is read as the cause of the repeats. With at least 465 (half) the utility term is read as the cause. In between, both contribute. One seed gives no test, and the other archive measures of the run are described only.

## Paper 2: transfer and token swaps

### Transfer to other language models against held-out null passages

**Purpose.** The printed probe score z is standardized by the mean and SD of the null passages on which the probes were fitted. An unseen passage without the concept therefore has a positive expected z. The size of this offset is not known, nor is it known what remains of z without it.

**What is run.** The stored best texts of `phase3b_templates_corrected` (3 arms), `phase5b_tier2_and_horizon_l8` (4 arms) and `phase6_track2b_dsl_full_input` (4 arms) are scored again in Pythia-160M and GPT-2 with the functions, probes, null passages and seeds of their runners. This gives 22 rows. Each is read against three sets of passages:

1. The null passages of the fit (stored reading).
2. The half of the null passages that took no part in the fit (held-out null).
3. 256 further WikiText-2 passages, used by neither and drawn without selection (unseen passages).

The third set is needed because the null passages are no random sample. They are what remains of the reference passages after the highest passages of every probed concept were taken out to fit the probes; in phase 5b, 350 of 1,024 remain. An ordinary passage can therefore score above the held-out null without any transfer. No text is generated.

**Check, read first.** Every row repeats its stored values: number of texts and concepts exactly, mean and SD of z within 0.01, share above zero within 0.015, AUROC and two-sided p within 0.005. If this fails for any row of a table, that table is not read, the caveat now printed in the paper stays, and the cause is found before anything is run again.

**Offset of the unseen passages.** Their mean score against the held-out null and against the null of the fit is reported for each table and model with its standard error, averaged over the probes. It is a result and no check: it may differ from zero, and whatever its value, it does not change which rows are read or how.

**Primary reading.** For each row, the mean over concepts of z against the held-out null, with the 95% t interval over concepts. Beside it stands the same quantity against the unseen passages, standardized by their mean and SD on each probe. The one-sided sign-flip p over concepts is exact up to 14 concepts and uses 10,000 draws above that. The larger of the two p values of a row is corrected by Holm's method over the testable rows of its table. Texts are not used as the unit. The intervals do not contain the sampling error of the passages' own mean, for which the standard error of the offset is printed.

**Second reading.** The score against the held-out null after subtracting the mean score of the arm's other texts on the same probe, with its own Holm correction. It removes what all texts of an arm share, such as style, and does not depend on the mean of the null passages.

**Rows that cannot be tested.** An exact one-sided sign-flip test over fewer than five concepts cannot reach 0.05. Such rows are left out of the Holm correction, and are printed with their means and as not testable. By the stored counts these are the two rows of the Direct-Goal programs (two concepts), so that the family has 6 rows in phase 3b, 8 in phase 5b and 6 in phase 6.

**What counts as shown.** A row lies above ordinary passages if the lower limits of both intervals, against the held-out null and against the unseen passages, are above zero and the corrected p is below 0.05. If it passes against the held-out null only, the paper says that the score is not distinguished from the selection of the null passages. The texts of a row carry their own concept into the model if the second reading has a lower limit above zero and a corrected p below 0.05. Transfer is claimed only if both hold. Arms are not compared by z. The AUROC values do not change and remain the basis for comparing arms. The held-out null is among their negatives for every arm alike, so that its selection may raise them all; this is not measured here.

**Expected.** Both readings hold for all rows of phases 3b and 5b. For the evolved programs on GPT-2, whose AUROC is below 0.5, the second reading does not hold. The unseen passages lie somewhat above the held-out null.

**What it can change.** The z columns and the caption of Table `tab:transfer` ("How large this offset is ... was not measured") and the paragraph after it; the sentence on z and p in the section on the longer runs and the two dictionaries; the p values in parentheses, the caption and the sentence on GPT-2 in Table `tab:track2b`. The registered H5 condition "transfer at chance" is scored by AUROC and is not affected.

### Token swaps with several pools of tokens

**Purpose.** The row "Random token swaps" used one pool of 2,048 tokens drawn from a vocabulary whose order differed between processes. Two runs with equal seeds and targets gave a gain of 0.262 and 0.407. The row is repeated with a sorted vocabulary and enough pools to know how much the draw matters.

**What is run.** The token-swap method of phase 3b, unchanged (five edits, ten steps per edit, twelve candidates per step), on the stored Cascading texts of the five seeds. There are 20 pools: shuffle seed 42, which the corrected audit uses, and seeds 1 to 19. The other three methods are not repeated, because they do not use the pool.

**Checks, read first.**
1. The stored edited texts, scored again, repeat all 25 stored gains within 0.001.
2. Target concepts, corpus NLL and NLL of the starting sentence equal those of the stored row.
3. A shuffle seed gives the same pool for all seeds, and different shuffle seeds give different pools.

If a check fails the row is not read.

**Primary reading.** Gain on the target. Each seed is averaged over the 20 pools, and the row is the mean and SD of these five values. The influence of the draw is the SD and the range, over the pools, of the mean over the five seeds. Drift in the edited text and loss on earlier edits are read in the same way. The two stored rows are printed beside it with the number of pools that gave a smaller mean.

**What counts as shown.** The new row replaces the printed one whatever its value. A stored row is called typical of the method if at least one and at most nineteen of the 20 pools gave a smaller mean. Token swaps gain less than direct evolution, which starts from the same kind of neutral sentence and is given no text of the target either, if the 95% paired-t interval over seeds of the difference in gain lies below zero. No claim is made against the library or LoRA, whose starting points differ.

**What it can change.** The row "Random token swaps" of Table `tab:comp_ufr_transfer`, the sentence that gives 0.407 against 0.262 for two sets of words, and the token-swap points in panels D and E of Figure `fig:deepity_cure`. The verdict on H5 does not depend on this row.

## Paper 2: rounding, random sentences and the rubric judge

No registered rule, threshold or verdict of H1 or H2 changes with their outcome.

### Rounding of the rotary frequencies

Three models score the recorded best texts of `phase3_sae_eot_corrected`: as in the runs, in bfloat16 with float32 frequencies, and in float32 throughout. Reported are the median and maximum of the relative residual difference, of the margin difference and of the likelihood difference, and the number of texts whose best concept or whose margin sign changes.

- The rounding of the frequencies is called smaller than that of the weights if the median residual difference `as_run - float32_rotary` is below that of `float32_rotary - float32_model`, and otherwise not smaller.
- The paper gets one sentence with the medians, the maxima and the two counts, whatever they are. Stored runs are not repeated on this ground, because all arms share the rounding.

### Random sentences at the number of distinct texts of the search

The quantity is the number of valid niches on the five audit views when only as many distinct random sentences are filed as the reference arm evaluated on the same seed. It is compared with the reference arm by the paired difference over the five seeds with its paired t interval.

- Interval entirely below zero: random sentences cover more concepts at an equal number of distinct texts.
- Interval entirely above zero: the search covers more.
- Interval containing zero: no lead is shown at that number.

The value replaces the bound in the text (expected loss of at most 4.6 niches, which leaves 37.6). Gate 2 stays with all 7,200 sentences.

### Rubric judge with its rubric

The judge with whole history items is compared with the stored judge, seed by seed, on lag-10 revisit rate, valid niches, effective rank and Top-8 margin, by paired differences with paired t intervals.

- The low breadth of the stored judge is attributed to the lost rubric only if revisit rate and valid niches both improve on all five seeds and both intervals exclude zero.
- If neither interval excludes zero, the text says that keeping the rubric made no measurable difference.
- Any other outcome is reported measure by measure without a cause.

The arm with frozen whitening must repeat its stored metrics exactly. If it does not, the comparison with the stored judge is not made until the difference is explained.

## Paper 2: Tracks 3 and 2B

Known when this was written: all results of the stored runs, among them the edits at fixed steps of Track 3 and the registered sweeps of Track 2B, and the null with 2,176 programs, whose five seeds finished today. Dry runs with one or two training steps per edit were made for Track 3; they contain no reading at equal learning. No sweep that was zeroed for its length had been scored by execution.

Also known, for part (b): the XOR edit on learned channels had already been made for the router with novelty bonus on the two seeds whose channels change. It leaves 0.994 of the error on seed 256 and 0.998 on seed 1024, and changes the four other channels by 5.4e-6 and 4.6e-6. On seeds 42, 137 and 512 the channels are the stored ones, so all networks are known there: the router leaves 0.992, 0.999 and 0.985, the dense networks between 0.40 and 0.85.

### (a) Track 3: forgetting at equal learning

**Purpose.** After a fixed number of steps the evolved router has changed the concepts that were not edited less than its dense copies, but it has also learned less of the edit. The question is whether it still changes them less where both have learned the same share.

**What is run.** Both evolved routers of the five seeds are taken from `phase7_shared_bridge_learned_edits`; nothing is evolved. The SGD and LoRA twins are trained again from the same seeds. The single edit (Adam and SGD), the three successive edits (Adam) and the XOR edit (Adam) are made at six learning rates and 1, 2, 4, 7, 12, 20, 35, 60, 100, 120 and 240 steps per edit, the same grid for every network. Learned share: one minus the edit error left, for three edits the mean over the edits. Change: mean squared change of the outputs that no edit names, over the channels that both evolved routers have learned (training R2 above 0.05).

**Interpolation.** For each network and seed all points are reduced to their lower envelope, i.e. the smallest change at which a share is reached. *Primary rule:* between two points the change is interpolated in the logarithms of share and change; below the first point it is proportional to the square of the share. *Second rule, as a check:* linear interpolation with the unedited network as the origin, the rule registered for Track 1. A network that does not reach a share has no value there, and the seed drops out of that comparison.

**Checks.** Stored fit of the routers, stored channels, stored values of the edits at fixed steps for the networks that need no trained twin (within 1% or 1e-6), parity of both retrained twins over the learned channels (R2 at least 0.99, PSNR at least 38 dB), a complete and finite sweep, and agreement of the sweep with the edits at fixed steps. If one fails on any seed, no result is read.

**Primary reading.** One comparison: evolved router against its dense SGD twin, three successive edits under Adam, at a learned share of one half, all five seeds, as log10 of (change of the twin / change of the router), with changes below 1e-6 set to 1e-6. If fewer than five seeds reach one half in both networks, the same comparison at one quarter is read instead and the number of seeds at one half is reported.

**What counts as shown.** The router changes less at equal learning if, under both rules, it is lower on all five seeds and the 95% paired-t interval of the mean log ratio lies above zero. It changes more if, under both rules, it is higher on all five and the interval lies below zero. Everything else is "no difference shown", which is not evidence of equality. With five seeds the two-sided sign-flip p cannot fall below 0.0625, so no result is called significant.

**Described only.** All other levels (0.25, 0.75), edits, controls (dense port, LoRA twin, direct multi-task network) and the change of concepts edited earlier. They are reported with both rules and do not change the primary result.

**Statement it can change.** Paper 2, Track 3: "Forgetting at equal adaptation was not measured in Track 3, and hence no advantage in forgetting follows from Table tab:shared_bridge_edits." The first half falls in any case. The second is replaced only if a lower change of the router is shown.

### (b) Track 3: the XOR edit on learned channels

**Purpose.** The stored XOR edit always takes channels 0 to 3, of which three on seed 1024 and one on seed 256 were never learned. The statement that the router hardly learns this edit should not rest on such channels.

**What is run.** In the same run the XOR edit takes the first four channels, in channel order, that both evolved routers have learned: 0 to 3 on seeds 42, 137 and 512, 1 to 4 on seed 256, and 3, 4, 5, 7 on seed 1024. Steps, rates and targets are otherwise those of the stored run.

**Checks.** Those of (a). On seeds 42, 137 and 512 the edit is the stored one and must return the stored values for the router, the dense port and the direct network.

**Reading.** Share of the edit error left after the fixed number of Adam steps. "The router hardly learns the XOR edit" is kept if the router with novelty bonus leaves at least 90% on average and more than each of the three dense networks on every seed; otherwise it is withdrawn.

**What this rule can and cannot show.** It is a confirmation and not a test. The first part is known to hold: the five shares left by the router average 0.99. The second part is known on seeds 42, 137 and 512, up to the retraining of the twins, and open for the dense networks on seeds 256 and 1024 only. It could fail there only if a dense network left more than 99% of the error.

**Open reading.** The largest share of the edit that the router learns at any of the six learning rates and up to 240 steps. If it is above 10% on average over the five seeds, the statement is limited to the fixed number of steps and the largest share is given beside it. If it is at most 10%, the statement holds for the whole grid.

**Described only.** The same largest share for the other networks, and the change of the four channels not edited, over all of them and over the learned ones. The change was known for the router and not for the dense networks on seeds 256 and 1024. On seed 1024 no learned channel is left outside the edit, so that seed has no value over learned channels.

**Statement it can change.** Paper 2, Track 3: the evolved routers leave 97.7% and 97.4% of the XOR error against 52% to 66% in the dense networks, and the rise of 0.760 relative to the single edit. These numbers are replaced by those on learned channels. The gate on this edit in the stored run keeps its result.

### (c) Track 2B: constant sweeps judged by execution

**Purpose.** A sweep counts as zero if one of its steps has an execution penalty below -0.05. The penalty includes the length of the printed text, so seven of the 27 active sweeps of Cascading and three of the 30 of Flat are zero only because a new constant made the text two or more tokens too long. The plan's clause that Fact(r) of Cascading exceeds that of the random null fails on these values.

**What is run.** The swept programs are rebuilt from the stored run files, and all their sweeps are scored again with the model, views, step values and functions of the run, whose input is not cut. No search is made. Besides the null of the run (384 programs per seed) the null with 2,176 programs per seed is scored in the same way.

**Checks.** The number of active sweeps agrees with the stored one, every stored Fact(r) is returned within 0.01, and no text was cut. If one fails, no result is read.

**Reading.** A sweep is judged by execution if the length term is left out of the penalty and everything else is kept. Per seed the mean over all active sweeps is formed, as in the registered reading. For each null two lines are reported: the sweeps as registered and the sweeps judged by execution, each with the difference, the 95% paired-t interval, the number of seeds and the sign-flip p. The null with the same number of programs as the search is the main one for the text. Direct-Goal gets no mean, since only one of its three swept programs per seed was stored.

**What counts as shown.** The registered clause keeps its result, a failure. The line by execution is descriptive and was added after that result was known. "The mean of Cascading is higher" states only the sign. A lead is called shown only if Cascading is higher on all five seeds and the interval lies above zero.

**Statement it can change.** Paper 2, Track 2B: the passage that gives 0.605 against 0.518 with the zeroed sweeps left out and says that the sign of the difference depends on a rule that has nothing to do with the effect of a constant. The values by execution take the place of those with sweeps left out. The sentence that Track 2B fails the plan's rule on this clause stays.

## Paper 3: conditional steering and the model loader

These rules were written before either measurement was run on a real model. Neither measurement can change a registered verdict: no clause of P3-H4 or P3-H5 reads the conditional steering arm, and a property of the loader applies to the unedited model and to every arm alike.

### A. Conditional steering of Suite B2 on Gemma-2-2B at the gain of Suite A

**Purpose.** In the stored run this arm steered with the gain of the graft (0.065). Suite A calibrated and stored a gain of 0.13 for it, and the Gemma-3 script uses the stored gain. The rows of this arm on Gemma-2-2B therefore describe a gate of half the intended strength.

**What is run.** The arm alone, on the five seeds of the stored run, with the settings, checkpoints, data, evaluation functions and thread count (six) of that run, once at the stored gain and once at the gain of Suite A. The generated texts of the new gain are scored by the two external models together with the stored texts of all other arms.

**Checks, printed before any outcome.** (1) The unedited model writes the stored texts and has the stored scores. (2) The arm at the stored gain reproduces the stored matrices of lift, forgetting KL and top-1 accuracy exactly. If both hold on all five seeds, the new row may stand beside the stored rows of the other arms. If either fails, only the two gains of this run are compared with each other, and the paper keeps the stored row and its caveat.

**Primary reading.** The share of the lift on T0 that is left after T6, and the forgetting KL over T0 to T5, both at the gain of Suite A. Also reported are the lift on the task just added, the WikiText-2 KL, the largest perplexity ratio and Integrity-32. The arm is not trained and gave the same values on all stored seeds, so five equal rows count as one measurement, and an interval against the graft reflects the spread of the graft only.

**What counts as shown.**

- Conditional steering holds T0 if at least 90% of its starting lift is left after T6. Below 90%, the statement that it holds T0 throughout is withdrawn for Gemma-2-2B.
- Its forgetting KL is called close to that of the graft only if the paired 95% interval of the difference contains zero, or if both values lie below 4e-4 nats, the level of bfloat16 rounding. Otherwise the arm with the smaller value is named.
- Its lift on the task just added is called higher than that of the graft only if the paired 95% interval excludes zero.

**Statements it can change** (sae_span_grafting/main.tex): the sentences on half strength in line 760, the rows of conditional steering on Gemma-2-2B in lines 816, 957 and 1001, and the comparison in line 932 (133% of the starting lift, forgetting KL 0.00062, difference to the graft).

### B. Two properties of the model loader

**Purpose.** The loader of the stored runs uses an attention routine that leaves out the soft cap of 50 on the attention logits of Gemma-2, and it rounds the frequencies of the rotary position encoding to bfloat16 together with the weights. What either does to the unedited model has not been measured.

**What is run.** The unedited Gemma-2-2B and Gemma-3-1B on the validation prompts of Suite A (64), of the six tasks of Suite B2 (96), and on 32 off-topic WikiText-2 passages, in float32 and in bfloat16. Each variant is compared with the model as the runs load it: the soft cap applied (Gemma-2 only), the frequencies in the other precision, and, in bfloat16 on Gemma-2, both corrections together. Two controls give the noise: a second, equal pass, and the same function computed by the other attention routine without the cap.

**Checks, printed before any outcome.** Equal passes give equal logits, and every variant was loaded as its name says. If a check fails for a unit, nothing is read from that unit.

**Primary reading.** The float32 units, for the soft cap and for the rounded frequencies separately: the mean KL divergence of the next-token distributions, the change of the cross-entropy of the reference continuations, and the share of positions whose most probable token changes. The bfloat16 units are descriptive, because there any change of the order of computation already gives a KL of the size of the rounding. An effect counts as measured only if its mean KL is at least ten times that of the control without the cap in the same unit.

**What counts as shown,** for each model and property:

- *Small:* on all three groups of prompts the mean KL is below 1e-3 nats and fewer than 2% of the top-1 tokens change, and on the two groups with reference continuations the cross-entropy changes by less than 0.002 nats, about a fifth of the smallest arm lift the paper interprets (0.0094). The paper then states the numbers and draws no further consequence.
- *Large:* on any group the mean KL is 1e-2 nats or more, or the cross-entropy changes by 0.0094 nats or more. The setup and the limitations of the paper must then say that the runs used a variant of the released model, and the author decides whether a suite is repeated with `experiment.exact_model: true`. Such a repetition starts with Suite A, because Suite B refuses checkpoints made with the other loader. Its Phase 0 artifacts (whitening, atoms, calibrated radius) would still come from the stored loader unless Phase 0 is repeated as well.
- *In between:* the numbers are given together with the sentence that they apply to the unedited model and to all arms alike.

**Statements it can change** (sae_span_grafting/main.tex): in line 1955, the sentence that the effect of the missing soft cap on the outputs was not measured; the rounding of the rotary frequencies, which the paper does not mention, is added there. The measurement does not cover the encoder of Paper 2.

## Paper 4: the radius-only control

Written before the run.

**Purpose.** P4-H1 contains a control: the fixed eight-atom graft of Paper 3 with the larger radius $\rho = 1.0$. In the registered runs only the cap was raised. The gain, which sets the size of the edit, stayed at its calibrated value (0.0255 on Gemma-3-1B, 0.065 on Gemma-2-2B), so the edit stayed small and the arm did not test the radius. The code was corrected later, but the deployed-gate runs copied the stored arm. The corrected control has therefore never been run with five seeds.

**What is known already.** The registered arm ends at 22.6% and 23.8%, which is the accuracy of the unedited model. A diagnostic with one seed on Gemma-3-1B, in which the gain followed the cap, stayed close to the unedited model in final accuracy and gained 0.34 nats at $\rho = 2.0$.

**What is run.** Only this arm, on Gemma-3-1B and Gemma-2-2B, seeds 42, 137, 256, 512 and 1024, on the six tasks of Suite C1. The gain is $\rho / 1.5$, the ratio of gain and cap in Paper 3. Data, router, number of steps, batches, thread count and Paper 3 checkpoints are those of the stored deployed-gate runs. In training and in evaluation the edit acts only on tokens that the router opens. No other arm is trained.

**Checks.** The run stops before training if the unedited model does not score exactly as in the stored run on every task, or if a Paper 3 input is another file. The reading then prints five checks before the outcome:

1. The seeds are the same in both runs.
2. The gain is the cap divided by 1.5 on every seed.
3. The unedited model scores alike on every task.
4. The router has the same keys, thresholds and recall as that of the recruited span with 256 atoms in the stored run.
5. On the scored test tokens that the router opens, the mean of $\lVert \Delta h \rVert / \lVert h \rVert$ exceeds the calibrated cap of Paper 3 (0.0382 and 0.0975) on every seed.

If check 5 fails, the edit has not left the ball of the registered graft and the arm says nothing about the radius. If any other check fails, the outcome is not read until the cause is found.

**Primary reading, for each model separately.** Mean top-1 accuracy on each task right after it was learned (`avg_current_top1_t1_t6`). This is the quantity of the registered clause.

- The ceiling clause of P4-H1 holds with the larger radius if the accuracy is below 40% on all five seeds.
- The refutation clause is met if the mean over seeds is above 55%.

**What counts as shown.** The accuracy is compared with that of the unedited model, seed by seed, with a 95% t interval over the five seeds. The script takes the cases in this order and prints the decision after the checks:

1. *The larger radius alone lifts the graft:* above the unedited model on 5 of 5 seeds, and the interval lies above zero. If the whole interval also lies within one point of zero, the decision reads "lifted by less than one point", and the text has to give this size.
2. *The larger radius alone does not lift it:* the whole interval lies within one point of zero.
3. *Undecided:* anything else, and any reading of fewer than five seeds.

The held-out gain in nats, the change on the base skills, the final accuracy and the differences from the recruited spans of 16 and 64 atoms in the stored run are described and not tested. A gain in nats without a gain in accuracy is reported as such. The two models are not pooled.

**What it can change.** The registered score of P4-H1 keeps the stored arm. The new arm appears beside it as a described line, together with the verdict that P4-H1 would have with this arm. That verdict stays 'refuted' whatever the outcome, because other refutation clauses are met on both models. In the merged manuscript (`sae_span_grafting`) the following can change:

- the paragraph in the section on Suite C1 which says that the control 'does not test this', and its last sentence, that the ceiling cannot be assigned to the span alone
- the two rows of the P4-H1 scorecard with the remark that the larger radius is not tested
- the sentence in the appendix which says that this control does not test part 1 of the theorem on plasticity

If the ceiling clause holds and the accuracy is not lifted, the text may say that a larger radius alone does not raise the accuracy of the eight atoms at $\rho = 1.0$. It may not say that the span is the cause, since the 16-dimensional read and the small number of parameters remain. If the accuracy is lifted, the text has to say that part of the ceiling was owed to the small edit.

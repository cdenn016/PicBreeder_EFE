# Check of the three papers against the stored results, 28 December 2026

This check compares the last section of `PUBLICATION_ROADMAP.md` (repository at commit 4204812) and the three manuscripts (vault `main` at afec425) with the result files stored on the workstation. No experiment was run, and no manuscript, roadmap or result file was edited. Stored files were read and light recomputations were made with `C:/anaconda/python.exe` on at most 4 threads per process. The result folders are not under version control, so "stored" below means read on this computer. Paper 1 folders are named without their root `outputs/paper1/`; `paper2/`, `paper3/` and `paper4/` lie under `llm_efe_picbreeder/outputs/`. Line numbers are those of each paper's `main.tex`.

## Result

No mismatch found changes the verdict of a registered hypothesis. Paper 1 has two rounding errors. Paper 2 has no wrong table value, but its abstract states the equal-learning forgetting range for one of the three dense networks only. The merged draft prints four perplexities and two constant-answer values that no stored file holds, shows in one scorecard row the registered reading where the paper scores a stricter one, and gives the equal-gain factor in its introduction, discussion and conclusion without saying that the reading rule was corrected after the outcome. Protocol 5 can be dropped by its own condition. All numbers that the roadmap lists without a source can be traced except the wall time and the parity figure under 4.2, the 39 pages of Paper 1 on 22 December, and the counts of checked numbers of 21 December.

## The roadmap's list "For the author to confirm"

### Item 1, completeness of the result folders

Every folder that `outputs/INDEX.md` lists as finished exists and holds its output files, and none of the folders that the index prints in italics exists. The check looked for the final summary, analysis or report files and did not reread their contents. The entries for which the manifest of 23 December gave estimated hours all have their final files.

### Item 2, outcomes of 27 and 28 December

Protocol 7 is stored as undecided on its primary arm: the ratio for the equal blend of SAE decoders is 4.77 with interval [1.91, 11.89] and p = 0.93 against 5 (`paper3/p3_suite_a_fp32_labelfree/P3_SUITE_A_FP32_LABELFREE_REPORT.md`). The radius control at twice the gain passes all five checks and reads "not lifted", with a mean change of current-task accuracy of -0.0018 [-0.0060, 0.0024] against the unedited model (`paper4/p4_gemma2_2b_radius_control_gain2/radius_control.json`). Both runs of the sparse control read that the smaller change in Track 3 cannot be credited to the search. In the first run the pruned networks change less than the dense twin (log10 ratio 2.15 [1.29, 3.01], five of five seeds) and the router is not shown to lead them (0.51 [-0.95, 1.97], p = 0.50). In the second, designed after the first result was known, the lead is 1.28 [-0.37, 2.94], p = 0.125 (`paper2/phase7_shared_bridge_unevolved_sparse` and `..._all_connections`). The edits from a common start alone, the repeat of the unmodified Track 3 network and Track 3 without the novelty bonus are all in Paper 2 (lines 942 to 950, 455, 1172 and 1184). The repeat agrees with the printed run in all 6,552 aggregated entries.

The three runs of 28 December were read again from their files by their written rules. With the exact kernel 32 of 12,000 winners repeat an earlier one, against 929 in the stored run, so the rule reads the saturation of the random features as the cause; effective rank falls from 116.2 to 106.0 and the share of winners with a positive margin from 0.226 to 0.142 (`phase10_branching_vitb16_1000` and `..._exact`, one seed). With elite copies barred the fixed-goal search returns to earlier pictures in 36.3% of late winners and the broad search in 0.00% (difference 0.36 [0.12, 0.61], p = 0.016, ten seeds), which is case 2 of the rule. The returns come from six of the ten seeds, and breadth is lower for the fixed goal on all four measures (p = 0.002 each; `semantic_emergence_10seed_barred`). For the judge with its rubric, no interval of the four measures excludes zero and the frozen reference arm repeats its stored values exactly (`paper2/phase2_observer_judge_whole_prompt` against `paper2/phase2_observer_corrected`).

### Item 3, protocol 3 and protocol 5

`paper4/p4_equal_gain/P4_EQUAL_GAIN_REPORT.md` records "claim (span protects at least twofold at equal gain) refuted": the ratio of the unconfined edit to the span is 0.03, 95% interval [0.02, 0.05], over 18 clusters, p = 0.000008 against 2. Protocol 5 was to run only if protocol 3 supported the claim or left it undecided, so its condition is not met.

The merged draft prints a second reading, 0.34 [0.25, 0.45], whose rule was changed after the outcome. No stored result file holds it. Running the committed `analyze_p4_equal_gain.py` into a temporary folder reproduces the registered lines and the 0.34 in ten seconds, and the upper limit is below 2 under this reading as well. The temporary folder will not survive a cleanup, so a stored copy needs one rerun into a new folder under `paper4/`. The stored report also records that check 3, on the slowed edit, failed on both models. It concerns the comparisons with the slowed arm and not the primary one.

### Item 4, what the vault holds

The page counts at the merge commits are 50 for Paper 1 (Vault PR 298), 63 for Paper 2 (PR 302), and 79 and then 80 for the merged draft (PRs 299 and 305). All four merges are in `main`, which holds 51, 64 and 80 pages after PR 308.

### Item 5, backup

Not checked.

### Item 6, numbers without a source

The fit-difficulty correlations of Paper 1 recompute from `kumar_alignment_10seed/summary.json`, `phase12_object_ufr/summary.json` and `ufr_forgetting_10seed/summary.json`. Every rho agrees to the printed digits (+0.4451, -0.208, +0.5124, +0.3232, -0.9025, -0.8842, +0.7697), and the p values agree within the sampling error of a Monte Carlo permutation test. No stored file holds the correlations themselves.

The correlations under 4.1 (rho 0.5476, p = 0.00143; rho 0.7226, p = 4.43e-6) recompute exactly over 31 arms from the `summary.json` files of `paper4/p4_gemma3_1b` and `paper4/p4_gemma2_2b`.

The accuracy, lift, drift and off-atom values under 4.2 are in `paper4/p4_plasticity_diag/summary.csv` and its report. Two figures there have no source. The stored run took 3,517 s (58.6 min) and is dated 20 December, against 52.8 min in the roadmap, and the parity of L13 to L25 is not recorded in the folder. A later run appears to have rewritten the folder that the entry of 15 December describes.

The values under 2.3 are in `paper2/phase7_shared_bridge_u1u2_rerun`, the 498 s included, and the 9 of 12 gates are in `paper2/phase7_shared_bridge`. The symmetry values under 2.5 are in `paper2/phase1_track1_10seed/summary.json`. The two p values do not conflict: 0.671 is the one-sided and 0.660 the two-sided value of the same test.

No source was found for the 39 pages of Paper 1 on 22 December; the one PDF of that day found on disk, a backup made at 18:15, has 42 pages. No source was found for the counts of 1,620, 4,100, 970 and 144.

## Paper 1

### The writing checks of the roadmap

Every outcome that the roadmap names is in the text, and its numbers and verdicts agree with the stored files apart from the second mismatch below: protocol 1 (lines 349, 551, 553), protocol 2 (461 to 497), protocol 8 (698, 741), the runs of 23 to 25 December (243, 285, 349, 618 to 628, 707, 735, 768, 1166, 1170, 1243, 1249), the exact kernel with its limits (363, 768, 902) and the barred search regimes with theirs (394). The score ablation is nowhere listed as not repeated. Protocol 1 had said that `tab:ablations` would gain a row for random parents with copies barred in either case. The table has no such row, and the numbers stand in prose.

### Mismatches

| Line | Text | Stored | Source |
| --- | --- | --- | --- |
| 1084 | final population, fixed goal: 16.5 nodes | 16.4458, which rounds to 16.4 | `semantic_emergence_10seed_f64/summary.json` |
| 707 | combined p = 0.94 with unreached graphs ranked last | recomputes to 0.9346, which rounds to 0.93; no file stores the combined p | `picbreeder_positive_control_lr1e-4/units` |

### Tables and their folders

Of 24 tables, 23 agree in full; in `tab:withdrawn` only the column "Reported now" was compared. Three tables print values that the summary file of the folder named by the index does not hold. All three agree with a recomputation, so they are gaps in the index or in the stored files and not errors in the paper. The KoLeo rows "as stored" of `tab:scaling_2000` are recomputed from checkpoints (the summaries hold -0.685, -0.820 and -0.837 for DINOv2 against the printed -0.727, -0.869 and -0.871). The symmetry rows of `tab:picbreeder_basis` use the pooled formula of the caption on the stored genomes (the summary holds another definition). The dense-twin column of `tab:kumar` comes from `twin_fit_2026-12-27`, which the index does not name for this table, while `kumar_alignment_10seed` still holds the older count of 17.9 novel maps.

## Paper 2

### The writing checks of the roadmap

No passage credits the search with the smaller change on concepts that are not edited in Track 3. The uncertainty of that comparison has numbers only at lines 1200 and 1204 and words at line 1387; the abstract, introduction, limitations and conclusion give none. The text does not blame the lost rubric for the low breadth of the judge (line 771). The factor of 4.24 is no longer anywhere in `main.tex`, so that open decision is settled in the text. The Phase 1 "NO-GO" row of the plan is read as a refutation at lines 99, 412, 473, 713, 1330, 1360 and 1365.

### Mismatches

No table value disagrees with its stored file. Four passages do, or claim more than the file holds.

| Line | Text | Stored | Source |
| --- | --- | --- | --- |
| 84 (abstract) | at equal learning the dense networks forget 0.87 to 1.21 times as much | that is the range of the SGD twin; the dense port gives 0.96 to 1.75 and the ReLU twin 0.99 to 1.18 | `paper2/phase1_track1_10seed/summary.json`; line 700 itself gives 0.96 to 1.75 |
| 84 (abstract) | evolved networks forget two to four times less than the dense ones | 2.1 to 3.5 for port and SGD twin; the ReLU twin gives 2.6 and 4.6 | `tab:matched` |
| 632 | 0.52 of 1.05 identity nodes per network | 424 nodes over 400 networks is 1.06 | `paper2/phase1_track1_random_graphs/units/nulls` |
| 1482 | -7e-15 | a rerun gives -1.2e-14, round-off in both | `check_theorems_paper2.py` |

One disclosure is worth a sentence. The 19 of 20 retained bursts (lines 857 and 1356) come from a rule that counts as retained an unchanged source that still leads its niche. The flags stored with the runs give 13 of 20, or 65%, which is below the plan's refutation limit of 85%; at 3,600 evaluations they give 26 of 30 against 29 of 30. The text states the counting rule, but `tab:departures` does not list it. H3 is refuted on its margin clause either way. Line 944 also draws "We conclude" from the common-start edits, which were run without a rule.

### Candidates for the main finding

The order is by how much the evidence can carry. No candidate supports a claim that novelty search gives better organized or less forgetful networks. Gemma-3-1B, one of the two language-model teachers, also guided the text searches.

The first candidate is that the difference in the number of distinct internal maps belongs mostly to sparse graphs built from the same parts and not to the wiring that the search found. Random rewirings show 93% of the gap (registered statistic D = 0.303 [0.275, 0.331], p = 1.9e-6, 20 seeds; `paper2/phase1_track1_random_graphs`). The rule was written before the run and after the Track 1 results were known, and no model scores the measure. The limit is large: without pass-through units the rewirings show 54%, the rule is undecided (D = 0.009 [-0.043, 0.061]), and the evolved networks keep 0.101 [0.038, 0.165] more. A control with growth and no selection would be needed to say more.

The second is that the advantage in forgetting after a fixed number of steps disappears at equal learning. The dense SGD twins forget 2.35 and 3.54 times as much under the fixed schedule, on ten of ten seeds. At equal adaptation the ratios are 0.87 to 1.21 against the SGD twin (smallest p = 0.16) and 0.96 to 1.75 against the dense port (smallest p = 0.066); one of the eighteen comparisons reaches p = 0.006 before Holm correction and 0.26 after it (`paper2/phase1_track1_10seed`). The equal-learning comparison was added after the first campaign. It is not an equivalence test, which would need a margin set in advance and new seeds.

The third is that ordinary sentences fill more concept niches than the search: 104.2 against 66.8 of 125, difference -37.4 [-41.2, -33.6], ten runs each (`paper2/phase3b_selection_null`). The comparison was planned but has no decision rule, the arms are not level in likelihood, and the budget is 1,200 evaluations.

The fourth is that selection adds little over random parents: 66.8 against 61.2 niches, +5.6 [2.3, 8.9], p = 0.0037, ten runs, by a rule fixed before the runs (same folder). Part of this holds by construction, no contribution of the novelty term was detected (a random number in its place changes the count by +0.3 [-3.7, 4.3]), and a uniform draw over niches is not beaten.

The fifth is that sparse networks, evolved or pruned, change unedited outputs less than the router's dense twin (log10 ratios 2.15 [1.29, 3.01] pruned and 2.66 [1.26, 4.05] router, five of five seeds, p = 0.0625). The twin is not the pruned network's own, the graph cuts 6 of 14 concepts off from the edit, and only single edits were measured.

The sixth is that the curated template search covers no more concepts than random sentences (35.0 against 42.2, difference -7.2 [-16.3, 1.9], five seeds; `paper2/phase3_sae_eot_corrected`). The curated search has the higher margin among its best eight (0.841 against 0.776, five of five seeds).

Weaker candidates are that refinement bursts lower the number of niches (by 10.6 and 12.4; `paper2/phase3b_deepity_cure_l8` and `paper2/phase5b_tier2_and_horizon_l8`); that a language-model mutator passes the filter where templates fail (67.4 against 1.6 niches, without a rule, and largely a statement about fluency); that the lead of the edit library came from its starting text (0.739 for direct evolution against 0.610 at equal tries; `paper2/phase3b_edits_common_start`); and that the connection cost produces the modularity of Track 3 (0.564 with it and 0.102 without).

My advice is to build the paper on the first two candidates, with the third and fourth as their counterpart on the text side, under the subject of what matched controls remove. That is a framing and not an additional result, and the first candidate overlaps with the network section of Paper 1.

## Merged draft

### The writing checks of the roadmap

The abstract, introduction, discussion and conclusion each tie the fivefold factor to equal numbers of steps and then give the reversal at equal gain. The abstract says that the equal-gain reading rule was corrected after the result had been seen, and so do line 1498 and the limitations (line 1709). The introduction (line 100), the discussion (line 1700) and the conclusion (line 1712) give the factor of about three, or 0.34, without saying so. The equal-gain section also reports the registered 0.03 and the spread of the other readings.

The text says which arms of Suite B2 were kept from the registered run (lines 819 and 821), and this agrees with the run files. The radius control at twice the gain is marked as not registered (line 1209). Protocol 7 is called "open" (line 702), which the text defines as its undecided category (line 682); the introduction gives the ratios without saying that the test was undecided. The deployed-gate runs and protocol 11 are in the text, and their tables agree with the stored reports.

### Mismatches

| Line | Text | Stored | Source |
| --- | --- | --- | --- |
| 1062 | conditional steering on Gemma-2-2B, perplexities 23.2/28.2 and 16.4/18.4 | no stored file holds them; the only audit of that rerun arm was made without a start token and reads 20.0/23.7 and 15.7/18.2 | `paper3/p3_cast_gain_gemma2_2b/summary.json` |
| 1817 | off-atom energy at least 58%, "yes" on both models | the clause as scored also requires more than a random direction, which neither model meets; line 526 says so | `paper4/p4_gemma3_1b_rescored` and `p4_gemma2_2b_rescored`, `c1_scored_on` |
| 2106 | content norm 16,039.9 | 16039.953, which rounds to 16,040.0 | `paper3/p3_phase0_sanity/summary.json` |
| 2386 | margin at most 0.84 of the bound | a rerun gives 0.794, so the inequality holds | `check_theorems_merged_draft.py` |

The values on line 1062 may come from a rescoring with a start token that was not saved (`run_p3_cast_gain.py` has the option `--external-ppl-bos`); this was not verified. In the scorecard the dagger marks a clause that was scored otherwise than registered, yet the entry at line 1817 shows the registered reading. The constant-answer values 33.0 and 32.9 (line 1518) have no stored source. The theory-check tables have no stored output and were compared with a fresh run of the script.

The equal-gain numbers of lines 1496 to 1504 and the figure `c1_equal_gain.png` agree with the recomputation of item 3. The vault's `suite_b2_course.png` agrees with the current run files where it was compared, and the copy in `paper3/manuscript_figures` is older.

## What was not checked

In Paper 1 the running text outside the listed points was not checked systematically; examples are the section on the shift penalty (lines 365 to 376), the perplexities on line 356 and the random-network twins on line 628. In Paper 2 `tab:departures` was checked for its numbers and not row by row against the plan, the positioning and substrates tables hold no stored numbers, and several secondary readings in the prose were left out (lines 91, 700, 704, 706, 738, 1002, 1152, 1192 to 1197, 1230 and 1322, and the program-parsing counts of Track 2B). The identity-node variants on line 632 need the corpus. In the merged draft the running text of Suites A, B1 and C1 to C3 was not checked systematically, nor the count of continuations above perplexity 1,000 (line 1072), the axis extents on line 1492 or the count on line 2456. Only the merged draft's figure files were compared.

The per-table comparisons were made by three reading agents, one per paper. The mismatches listed above were checked again against the stored files or the rerun outputs, as were the findings of items 1 to 4 and 6. The agreements in the tables, and most line references in the writing checks, rest on the agents' reading alone.

## For the author to confirm

1. Whether the stored results have been backed up.
2. Whether protocol 5 is now recorded as dropped.
3. Whether `analyze_p4_equal_gain.py` should be rerun into a new folder under `paper4/`, so that the printed 0.34 has a stored file.
4. Where the four perplexities on line 1062 of the merged draft come from, or whether the audit should be rerun with a start token.
5. What the Phase 1 "NO-GO" row of the plan of Paper 2 was meant to be.
6. Which finding Paper 2 is built on.

# Peer review of 2026-12-21: the ten reviewer reports in full

Companion to [peer-review_2026-12-21.md](peer-review_2026-12-21.md), which condenses and orders these reports. Ten reviewers worked independently on 2026-12-21: eight on evidence, mathematics, consistency and framing, two on the literature. Their text is unedited except that absolute paths are shortened and references to temporary scripts are removed; each finding states its evidence in enough detail to be repeated. Line numbers of Paper 1 refer to the version before the edit of 2026-12-21 (vault commit 91785d8). `M34` is the merged draft `sae_span_grafting`. The reviewers were given a list of findings the lead reviewer had already established, which they cite as P1-a to P1-e, P2-a to P2-d and M34-a to M34-c; these appear in the main report.

## P1-E. Paper 1, evidence and statistics

The printed numbers in the tables I was assigned reproduce from the stored files, with a few small slips. The errors are in what is compared, what is left out, and what the later controls overturned. The abstract's spacing claims, its ranking of the replay ensemble and the exact GP, and its closing inference about sparse graphs do not survive the controls of 2026-12-20 and 2026-12-21. Three problems are new here. The 80.5% revisit rate is a property of CLIP space, since the broad search scores 72.3% in the same space. The "collapse" without the score is mostly the re-selection of unmutated elite copies. The objectness ablation omits that removing the score raises objectness on nine of ten seeds. What stands is narrower: fewer returns and wider archives than two neural ensembles and pixel surprisal, a wider archive when the score is added to the objectness utility, and a set of honest nulls. On the author's doubt about 38 dB, no conclusion I checked depends on that number; the R^2 clause does more excluding among the RFF-BLR genomes.

Recommendation: major revision.

### P1-E-1. Selector half: sentences contradicted by the clone-free, saturation, shift-penalty and offspring-selector controls, with replacements

Severity critical; follows from an established item. Where: P1 L66, 75, 88, 91, 109, 148, 189, 194, 277, 282-297, 306, 310, 312, 314, 316, 318, 508, 514, 880, 899-901. Data: outputs/paper1/knn_clone_control_10seed/analysis.json (primary_family, table1_clone_free_family), outputs/paper1/shift_penalty_control_10seed/analysis.json (registered_family, followup_family), docs/rff-saturation_2026-12-20.md, docs/efe-offspring-selector_2026-12-20.md

Claim: "a replay-trained neural ensemble and an exact Gaussian process space them more evenly still" (L75); "the posterior is what keeps the archive evenly spaced and free of returns" (L314)

Evidence: P1-a and P1-b are the lead's items. The rest follows, by line.
(1) L75, 91, 312, 508, 880: the replay ensemble spaces more evenly. Found: with copies barred, RFF-BLR is ahead of it on 10/10 seeds, ratio 1.050, Holm p 0.0195. Write: "With unmutated elite copies barred, the archive is spaced 1.05 times as widely as the replay ensemble's, 1.22 times the no-replay ensemble's and 1.59 times pixel surprisal's (10/10 each, Holm p = 0.0195), and 0.95 times as widely as nearest-neighbor novelty's (0/10, Holm p = 0.012)." This also replaces 12.0, 10.5 and 1.09 in L312 and L899-900.
(2) L75, 91, 316: the exact GP spaces wider still and "shows what the finite feature map costs". Found: the clone-free difference is 1.2% (9/10, Holm 0.055). Archive rank is 87.7 against 88.0 (p = 0.75). The stored GP runs selected at a late perplexity of 21.9 against 7.8 (n_eff in metrics.jsonl, generations 85 to 199), so that row compares selection pressures. Write: "With copies barred, ten seeds do not separate the two."
(3) L314 says penalized ASAL does not reach RFF-BLR's spacing, network size or memory. L277 asks whether the penalty explains "our advantage over ASAL". Found: all three differences vanish. Spacing ratio 1.011 [0.996, 1.026], Holm 0.38. Late revisits 8 against 10, Holm 0.83. Hidden nodes 21.4 against 22.7, RFF-BLR larger on 4/10, p = 0.50; I computed this from the clone-barred metrics.jsonl files, and no document reports it. Write: "Nearest-neighbor novelty with the same penalty matches RFF-BLR on every archive measure, and there is no diversity advantage over ASAL to explain."
(4) L189, 310, 508: memory distinguishes the selector. Found: clone-free late revisits out of 22,800 are GP 0, k = 1 novelty 0, k = 3 novelty 1, RFF-BLR 8, penalized k-NN 10, k = 15 novelty 12, replay 86, no replay 646, pixel 1,010. The measure ignores lags under ten generations, so none of RFF-BLR's 113 exact repeat winners counts. Write: "fewer returns than both neural ensembles and pixel surprisal; not separable from other archive-based selectors." The 24x to 162x in L901 become 11x to 81x.
(5) L316, 514: the posterior separates new from familiar "for a few thousand winners and loses the finer distinctions first". Found: the ranking of new candidates survives (Spearman 0.94 with the exact kernel after generation 84). What fails is the rejection of exact copies. Their standardized score rises from -3.6 to -0.9 once about 1,024 points are stored, at generation 85 of 200. Repeat winners per run are 9.8 predicted and 11.3 observed. Write that.
(6) L75, 88, 109, 148, 194: "one-pixel shift". Found: the second view is a half-pixel diagonal bilinear resample, which is a 2 by 2 box average. It tracks blur (rank correlation 0.92) more than translation (0.77). Aliasing is 45% of the shift variance in unpenalized populations. Write that.
(7) L318: "some of the extra spread" does not survive a shift. Found: in anti-aliased renders no extra spread is detectable (+0.001, 4/10, Holm 0.94). L314 and L508 call the penalty useful to any novelty selector. Found: it costs nearest-neighbor novelty about 3% of anti-aliased spacing (9/10, Holm 0.023) and about 3 units of CLIP rank. Write "a trade".
(8) L66, 88, 221: the name. Found: a selector that scores parents by the full expected free energy of a calibrated offspring model collapses to flat images on 10/10 seeds (79% late revisits, archive rank 19.5). Only its parameter-information term selects well. Write "information-gain selection" and report the test.
(9) L277, 312: "2,400 distinct winners". The count is of genome IDs; NEAT's two unmutated elites receive new IDs each generation. Method never mentions elitism.
(10) L312: third on CLIP rank. Clone-free it is fourth (18.8, behind 21.9, 20.5 and 18.9).

Fix: Replace Table 1 and the five-seed table with the clone-barred runs, state elitism and the second view in Method, and edit the listed lines as written above.

What would show this finding wrong: A clone-barred rerun on fresh seeds in which RFF-BLR beats penalized nearest-neighbor novelty on spacing, revisits or network size after Holm correction.

### P1-E-2. Representation half: sentences the Picbreeder positive control and the cyclic-forgetting test make obsolete, with replacements

Severity critical; follows from an established item. Where: P1 L75, 91, 443, 484, 488, 498, 500, 502, 508, 512, 852. Data: outputs/paper1/picbreeder_positive_control/analysis.json, outputs/paper1/cyclic_forgetting/analysis.json (part_b), outputs/paper1/kumar_alignment_10seed/summary.json (per_seed.*.layerized_efe.maps_pca)

Claim: "it therefore appears to belong to the sparse graphs on which NEAT searches rather than to open-ended selection" (L75, repeated at L502 and L508)

Evidence: (1) L75, 502, 508, and L500 ("a sparse graph drawn at random shows the signature"). Found: the released skull, butterfly and apple have more novel maps per live unit than the paper's own random generator produces (89th to 100th percentile). They sit inside the range of rewirings of their own parts (Fisher p = 0.98 and 0.82 on the two denominators). Hidden symmetry energy separates them, and mostly restates that their pictures are symmetric. Write: "These proxies do not identify the networks in which the property was described, so the comparison says nothing about selection in either direction."
(2) L91, 484: "a tenth as many" novel maps. Found: the released genomes show the same contrast (14 against 123, 26 against 197, 55 against 613), and it follows the unit counts (18, 28 and 77 structural units against 124, 203 and 740 trained units). In the paper's ten heroes the graphs average 18.2 structural units against 90.2 trained twin units, a ratio of 0.20, beside a novel-map ratio of 0.127. Write that most of the count ratio is the number of units.
(3) L484: "So far this agrees with Kumar et al." Found: the human-bred genomes have sweep jitter 2 to 5 times that of the random generator (Holm p = 0.035), and their straightness is not higher. Write that agreement cannot be claimed from these metrics.
(4) L443: "We asked the question in their terms." Write "through proxies that fail a positive control".
(5) L488: "this null does not test their hypothesis". Found: the published cyclic protocol has now been run at 112 pixels. Seven of ten heroes admit a task. The graph forgets less than its dense twin on 4/7 (twin-to-graph error ratio 0.90, 95% interval 0.18 to 4.5, p = 0.88) and on 3/5 at parity (p = 0.81). Matched random graphs do the same. The three Picbreeder graphs forget 2.3, 2.7 and 5.0 times less in the same pipeline, with one genome of three at twin parity. Write that.
(6) L75, 91, 502: "no protection against forgetting". Write "none was detected under either protocol; an advantage of up to about 4.5-fold is not excluded, and three heroes had no task".
(7) L498: neither selection nor growth is needed to reach the evolved levels. Write that random graphs reach levels the human-bred genomes do not, so the levels are not the phenomenon.
(8) L512: the parity rule keeps "only the images that gradient descent finds easy". Found: a dense GELU network of 8 layers of 64 fits six of seven heroes at 43.7 to 63.7 dB. Write that the failure belongs to the matched architecture and budget.
(9) L512, last clause. Write that a usable measure must first separate the Picbreeder genomes from rewirings of their own parts.
(10) L852. Add that hero single-weight sweeps do not differ from size-matched random graphs on any of five registered CLIP-attribute statistics after correction.

Fix: Rewrite Section 7's conclusion, the abstract's last clause and the Discussion as a result about the proxies, and report the positive control and the cyclic test in the text.

What would show this finding wrong: A proxy from Section 7 that separates the three released genomes from rewirings of their own parts in the claimed direction after correction.

### P1-E-3. The 80.5% revisit rate of the fixed goal is a property of CLIP space: the broad search scores 72.3% in the same space

Severity high; new. Where: P1 L330, Table tab:semantic_regimes L810, also L310 and L880. Data: outputs/paper1/semantic_emergence_10seed_f64/runs/{broad_semantic_efe,fixed_goal_skull}_seed*/checkpoints/gen_0099.pt (archive_embeddings, archive_gens); scripts/run_semantic_emergence.py L583, L764-772

Claim: "The search circles: 80.5% of its late winners nearly copy an earlier winner in the selector's own space (10/10, p=0.002)"; the broad search has "no late revisits on any seed"

Evidence: The fixed-goal rate is measured on CLIP ViT-B/32 embeddings. The other two arms are measured in DINOv2-based spaces. The code comment beside the metric says the native rate is "NOT comparable across regimes".
The broad arm's archive stores both embeddings: columns 0 to 383 are DINOv2 and columns 384 to 895 are CLIP. The CLIP half reproduces the stored clip_pairwise_cos_dist to five digits. I applied the same rule to it (cosine above 0.95, at least 20 generations older, after generation 20).
Broad search in CLIP space: 0.723 (seeds 0.78, 0.78, 0.72, 0.78, 0.68, 0.69, 0.71, 0.67, 0.70, 0.73). Fixed goal: 0.805. The gap is 8 points (8/10 seeds, p = 0.012), where the paper reports 80 points against zero.
The cause is that CLIP embeddings of these images lie in a narrow cone, with mean pairwise cosine 0.887.
Two other arms confirm it. The full system of tab:orth_ablation revisits 0.04% in DINOv2 space and 73.4% in CLIP space over its first 100 generations. The no-score arm there, which has a broad 64-concept goal, scores 80.3%.
In the common DINOv2 space the contrast is 23.8% against 0.01% (10/10). That number is sound and is already in the text.
Earlier reviews flagged the mixed spaces, and the DINOv2 value was added in response. The same-space CLIP value is new.
Two related slips. This section uses a gap of 20 generations while L277 defines the rate with 10. In Table 1 and the five-seed table the pixel-surprisal row is in pixel space (1,325 and 173), and in DINOv2 space it is 2,503 and 1,454. L880's statement that pixel surprisal returns less often on the registered seeds reverses there: 1,454 against 1,049 on the fresh seeds.

Fix: Drop the 80.5% and its test, or print the broad arm's 72.3% beside it. Lead with the DINOv2 rates, state the 20-generation gap, and put every row of the revisit columns in DINOv2 space.

What would show this finding wrong: A CLIP-space revisit rate near zero for the broad arm when recomputed from columns 384 to 895 of the stored archives.

### P1-E-4. The 'collapse' without the score is mostly the re-selection of unmutated elite copies, not a return to old regions

Severity high; new. Where: P1 L75, 91, 356-357, 381, 508, 910. Data: outputs/paper1/phase10_ablation_10seed/{control_a_no_bald,full_eot_efe}/seed_*/checkpoints/gen_0199.pt (archive_dino_embeddings, archive_gens); summary.json top8_unique_visual_clusters; src/efe_picbreeder/cppn/neat.py L433-445

Claim: "spacing narrows by a factor of 11 in typical nearest-neighbor distance, and 12.7% of late winners return to old regions" (L381); "every seed narrows into a few visual clusters and revisits old regions one time in eight" (L508)

Evidence: I recomputed the revisits from the stored archives and matched the printed counts: 2,899 of 22,800 late winners without the score, 9 with it.
Of the 2,899, 2,801 (97%) also have a near copy among the winners of the generation just before, and 2,350 (81%) are exact copies of an old winner. Only 73 (0.3% of late winners) return after an absence of nine or more generations, against 9 with the score. The images did not return; they never left.
The mechanism is elitism with a fixed score. NEAT carries two unmutated copies per generation, 398 per run. Without the score their utility does not fall, so they are chosen again. The no-score archives hold 394 repeated rows per run on average; the full system's hold 17.5.
The same test on Table 1 behaves differently: 502 of the 649 returns of the no-replay ensemble are real returns. So the classification does discriminate.
With duplicate rows removed, the spacing ratio falls from 11.2 to 1.29 (10/10, p = 0.002). The 2026-12-20 review reported 1.28 from one reviewer without recomputing it. The ratio of median nearest-neighbor distances is 1.25 as stored.
The loss of DINOv2 archive rank falls from 34% to 25% (75.8 against 101.3), and of CLIP rank from 44% to 24%. Both remain 10/10.
"Every seed narrows" is false. By the stored cluster count for the top eight, seed 137 without the score has 8 distinct clusters of 8, and the full system has 6 on that seed.
Post hoc deduplication can mislead, as the nearest-neighbor control showed, so the size of the remaining effect needs a clone-barred run.

Fix: Rerun Control A and the full system with copies barred (stored times of 239 s and 318 s per run give about 1.5 hours for 20 runs). Until then report the deduplicated rank loss, call the 12.7% persistence of elite copies, and remove the factor of 11 and "every seed".

What would show this finding wrong: A clone-barred no-score arm that still has a late revisit rate near 12% or a spacing ratio near 11.

### P1-E-5. The held-out critic scores the refined images below its negative prompts, and the paper does not say so

Severity high; new. Where: P1 L683, Table tab:budget_matched_heldout L745-749, L433, L494, L359, L409. Data: outputs/paper1/phase11_exaptation_heldout_b32/summary.json (per_run.*.burst.*.heldout_margin_final), outputs/paper1/phase12_cascading_10seed_heldout/summary.json; src/efe_picbreeder/diagnostics/heldout_critic.py L108-122

Claim: "The bursts do improve on their stones under the held-out critic" (L683); the top eight genomes "score no higher than flat branching's" (L433)

Evidence: The held-out margin is the mean similarity to four prompts for the concept minus the similarity to the hardest of eight negative prompts. A negative value means a negative prompt describes the image better than its concept does.
The mean burst result is negative for all five stones: eye -0.002, apple -0.004, butterfly -0.024, skull -0.010, mushroom -0.027. Only 12 of 50 burst results are positive: eye 5, apple 5, skull 2, butterfly 0, mushroom 0. Direct search is no better, at 15 of 50.
Cascading's own top eight average -0.013, flat's -0.015 and the injection control's -0.015. The values are printed in the burst table, but the text never states the sign.
The concept counts move with the critic. Under the search's own CLIP, 42.1 and 45.7 niches are positive; under the held-out critic, 4.6 and 3.9. That part was raised on 2026-12-20 and is still missing from the text.
The mushroom, the only object kept for the twin comparison and called recognizable at L494, is negative on all ten reruns.
The critic has not been calibrated on images people recognize. So either the images fail or the critic is too strict. I do not know which.

Fix: State the sign and the held-out positive counts in the text, the burst table's caption and Section 6. Score the released skull, butterfly and apple with the same critic to give its zero a meaning. Stop using "concepts found" as an encoder-free quantity.

What would show this finding wrong: A calibration showing that clearly recognizable CPPN images also score below zero under this critic, which would make the sign uninformative.

### P1-E-6. 'At least as strongly' depends on which novel-map metric is read; the 38 dB cutoff does not decide it, and the R^2 clause does most of the excluding among RFF-BLR genomes

Severity high; new. Where: P1 L75, 267, 500, 502, 508. Data: outputs/paper1/rconstruct_twins/summary.json (statistics.reference_vs_arm.num_novel_maps.r_construct.effect_vs_twin; records), outputs/paper1/selector_ablated_ufr_dense_v2/summary.json (records.efe_rff_blr)

Claim: "use fewer novel feature maps than gradient-trained twins ... and is shown at least as strongly, against their own twins, by random sparse networks" (L75)

Evidence: The abstract names the count of novel maps. On the count, the stored comparison has the evolved genomes ahead: -89.9 maps against -83.0 for random networks on the five shared admissible seeds, evolved larger on 4/5, p = 0.56. On all ten seeds without the parity filter it is -103.1 against -81.8, evolved larger on 7/10, p = 0.045.
L500 reports only the fraction, where the random gap is larger: -0.34 against -0.24, 3/5, p = 0.38. The two metrics point in opposite directions, and at the parity rule neither is significant.
The count follows twin size. RFF-BLR twins average 137.9 hidden units and random-network twins 102.0. Dropping the R^2 clause makes the fraction gaps nearly equal as well: -0.36 against -0.31 on eight seeds, p = 0.44.
On the author's doubt about 38 dB: for the RFF-BLR genomes, the weakest twin of each genome falls at 31.4 dB, at 34.4 dB, or at 40.9 dB and above. Every cutoff from 35 to 40.9 dB therefore selects the same genomes.
For the 50 random networks, with the R^2 clause kept, cutoffs of 34, 36, 38 and 40 dB admit 28, 26, 22 and 17 networks. The structural-fraction gap stays at -0.355, -0.360, -0.369 and -0.354, with every seed the same sign. The forgetting null holds at each of these cutoffs (p at least 0.15).
The R^2 clause costs more for RFF-BLR. It removes seeds 256, 4243 and 6067, whose twins all stopped at 42.2 dB with R^2 from 0.985 to 0.990. Without it the result is 8/8, gap -0.31, p = 0.008. With it the result is 5/5, gap -0.24, p = 0.063.

Fix: Say that random networks also differ from their twins on every seed and that ten seeds do not rank the two groups, giving both metrics. Keep 38 dB, state that 35 to 40.9 dB gives the same RFF-BLR set, and either drop the R^2 clause or train low-variance images past 42 dB.

What would show this finding wrong: A paired test on a size-free metric in which the random networks' gap to their twins exceeds the evolved genomes' gap at p below 0.05.

### P1-E-7. The objectness ablation omits that removing the score raises objectness

Severity medium; new. Where: P1 L339-381, Table tab:orth_ablation. Data: outputs/paper1/phase10_ablation_10seed/summary.json (regimes.*.metrics: heldout_view_mean_eot_margin, uniform_final_pop_pos_frac, uniform_archive_mean_top_niche_eot_margin, uniform_archive_mean_u_eot)

Claim: "The score does one thing, and it does it on every seed. ... What the score does not do is find more concepts" (L381)

Evidence: The summary file holds four objectness means for the same runs that favor the arm without the score. None appears in the table or text.
Mean margin of niche elites on the four held-out views: 0.0154 without the score, 0.0132 with it, higher without on 9/10 seeds, p = 0.0098.
Mean margin of niche leaders: 0.0179 against 0.0159, 9/10, p = 0.035.
Mean two-view utility of niche leaders: 0.0048 against 0.0016, 9/10, p = 0.0039.
Share of the final population with a positive margin: 24.6% against 8.3%, 10/10, p = 0.002.
The concept counts do not differ (35.7 against 36.4). So the score buys archive diversity and pays in the quantity this section is about. By the paper's own rule all four differences are significant.
The section is titled "From novelty to recognizable forms", so a reader needs this trade.

Fix: Add the held-out mean margin and the final-population positive share to the table, and describe the score as a trade of objectness for spread.

What would show this finding wrong: A recomputation in which the held-out mean margin does not favor the no-score arm on most seeds.

### P1-E-8. Second factorial: the selection test is not matched on connections, the random level quoted is the lowest of three, and a significant secondary result is missing

Severity medium; new. Where: P1 L496-498, 500, 502, 75. Data: outputs/paper1/selection_growth_factorial/summary.json (records.*.*.audits.num_enabled_conns), analysis.json (cell_means, per_seed_cell_means); docs/prereg-selection-vs-growth-factorial_2026-12-15.md section "Decisions fixed now"

Claim: "the grown cells are audited at the size closest to it"; "Random construction at the matched size thus reaches ... the lowest symmetry energy of any cell at that size"

Evidence: All printed values in L496-498 reproduce. Four things are missing or misdescribed.
(1) Size matching covers hidden nodes only. RFF-BLR genomes average 72.3 connections (range 58 to 84) and drift genomes 88.4 (74 to 101). Random graphs matched to each group differ by -0.075 in live novel-map fraction (8/10, p = 0.016). That exceeds the RFF-BLR against drift difference of -0.041 (7/10). Measured against each group's own random graphs, the selection contrast changes sign (+0.034, 5/10, p = 0.34). The text flags a size mismatch only for the fixed goal.
(2) The file holds three cells of random construction near 23 hidden nodes: 0.696 and 1.080, 0.713 and 1.218, and 0.788 and 1.370 (live novel-map fraction and symmetry energy). L498 and L500 quote the first, the lowest on both. Evolved RFF-BLR genomes are at 0.697 and 1.246.
(3) Secondary metrics named in the plan are not reported. RFF-BLR genomes have lower held-out error after fine-tuning than drift genomes (0.0119 against 0.0267, 9/10, p = 0.006, 0.018 with Holm over the four contrasts). They also have a lower structural novel-map fraction than their own random graphs (8/10, p = 0.023, Holm 0.070). This was raised on 2026-12-20 and is still absent. Much of the fine-tuning result comes from drift genomes doing badly: against their own random graphs RFF-BLR genomes gain little (8/10, p = 0.15).
(4) The plan reserved the sentence "the signature is already present in random sparse DAGs" for the case that S3 holds. S3 failed, and the plan's verdict is "unresolved". L498 reports that verdict, but L75, L502 and L508 state the S3 conclusion.

Fix: State that matching is on hidden nodes only, give the connection counts and all three random cells, add the two secondary results, and keep the abstract to the registered verdict of unresolved.

What would show this finding wrong: Connection counts for the two grown cells that agree when read from the stored audits, or a random cell near 23 hidden nodes below 0.696 and 1.080.

### P1-E-9. The three-regimes figure does not show what its caption claims for the broad search

Severity medium; new. Where: P1 L328-337, Table tab:semantic_regimes L803, figures/rerun_three_regimes_10seed.png. Data: outputs/paper1/semantic_emergence_10seed_f64/summary.json (gallery_manifest; per_seed.*.*.summary)

Claim: "The broad search finds eyes, faces and a heart; the fixed goal finds no skull, and two of its seeds end on a black canvas."

Evidence: The top row, pure novelty with no objectness utility, shows the same things. CLIP's labels for its ten tiles are 5 eye, 2 heart, 2 human face and 1 alien face. For the broad row they are 6 eye, 2 heart and 2 human face.
The highest margin in the figure is in the pure-novelty row (seed 2027, heart, +0.0438, against +0.0431 for the best broad tile). To my eyes the clearest eye in the figure is also there (seed 3141).
The best image per seed does not differ reliably: the maximum margin is 0.0329 against 0.0266, 7/10, p = 0.090. The table prints this row in bold without a test. The share of final-generation winners with a positive margin is 15.0% against 9.2%, 5/10, p = 0.45.
What the utility does change is the yield over the whole run, 11.5% against 3.1% (10/10), as the text says.
The black tiles are not where seeds end. They are the most skull-like genomes of whole runs, born at generations 82 (seed 256) and 61 (seed 2027). The figure draws archive peaks born between generations 7 and 99. The text's separate statement that three seeds end on a constant image is correct (seeds 42, 256 and 2027).

Fix: Say that both rows yield eyes, faces and hearts and that the utility raises the yield, not the best image. Describe the tiles as archive peaks with their generations, and add the p value to the maximum-margin row.

What would show this finding wrong: A blind naming test in which raters name the broad row's tiles more often than the pure row's.

### P1-E-10. The cross-concept cascade count measures ancestry, not refined content that travels

Severity medium; new. Where: P1 L255, 420, 437, Figure fig:cascading_lineage (panel D). Data: outputs/paper1/phase12_cascading_10seed/seed_*/cascading_efe/{metrics.jsonl,summary.json} (pop_burst_descendant_frac; cascade_analysis.niche_lineage_map), flat_matched_injection/summary.json

Claim: "Refined genomes travel. ... descendants of burst genomes lead 35.6 niches per seed in concepts other than the one they were refined for."

Evidence: A niche leader counts as a cascade if any ancestor came from a burst for another concept.
The outer population is almost entirely descended from bursts early on. The share first reaches 90% between generations 25 and 83 on every seed, and it averages 97.8% over generations 150 to 249. Panel D of the figure shows this.
I took the 356 leaders behind the count of 35.6. When they were born, a mean 97.2% of the population already had a burst ancestor. Of the 356, 239 are credited to more than one burst.
With nearly everyone a descendant, almost any leader for any concept is a cascade. The count would be high if the bursts had contributed nothing but takeover.
The control that injects unrefined genomes could supply the null. Its injected genomes were not tagged, so its descendant count is zero on all ten seeds.

Fix: Report the figure as the takeover of the population by burst lineages, or tag injected genomes in the control arm and compare the two counts.

What would show this finding wrong: A tagged injection control with a descendant-led niche count well below 35.6 at the same ancestry share.

### P1-E-11. Two stored controls for the sweep and sparse-twin results are not reported

Severity medium; new. Where: P1 L849-852. Data: outputs/paper1/weight_space_10seed/summary.json (per_seed.*.random_matched_cppn.report), outputs/paper1/ufr_forgetting_10seed/summary.json (per_seed.*.{efe_hero,sgd_twin}.probe2_symmetry); src/efe_picbreeder/diagnostics/weight_space.py L32-53

Claim: "the RGB RFF-BLR genome sweeps more straightly and smoothly than the ASAL genome of the same generation and color mode (8/10, p=0.014; 9/10, p=0.010)"

Evidence: The same experiment ran a seventh condition the paper never mentions: the hero's exact graph and activations with random weights and biases.
The evolved hero does not beat it. Straightness is 0.287 against 0.249 (8/10, p = 0.19). Jitter is 0.0028 against 0.0033 (4/10, p = 0.69). The RGB genome does not beat it either (5/10, p = 0.65; 4/10, p = 0.77).
The random-weight networks are smoother than the ASAL genomes on 10/10 seeds (p = 0.002). So the reported advantage over ASAL describes ASAL's shift-sensitive images. It does not show an evolved virtue of RFF-BLR genomes.
The second omission is symmetry. Main-text L484 reports lower hidden symmetry energy than the dense twins as part of the signature. Against the sparse twin with the same graph, the stored comparison is null: 1.018 against 1.059, 6/10, p = 0.74. This is the control that separates search from sparsity. The appendix lists four other metrics and leaves this one out.
Both omitted results support the paper's own cautious reading.

Fix: Add both controls to the appendix and state that random weights on the hero's graph sweep as straightly and smoothly as the evolved weights.

What would show this finding wrong: A larger sample in which evolved weights beat random weights on the same graph on either sweep metric.

### P1-E-12. 'Three recognizable objects' contradicts the paper's own caption, and the mushroom's low drift is not at a matched edit

Severity medium; new. Where: P1 L494, 672, 681, 699, 907; figures/rerun_showcase_2000g_512.png, figures/rerun_exaptation_before_after_512.png. Data: outputs/paper1/phase12_object_ufr/summary.json (per_object.mushroom.*.masked_forgetting, sparse_dag_efe_forgetting), outputs/paper1/phase11_exaptation/summary.json (runs.apple)

Claim: "The three recognizable objects refined in Appendix ... (eye, apple, mushroom)"; the mushroom's sparse graph has "DINOv2 drift of 0.02 against 0.36 for the dense twin"

Evidence: The apple was not refined. Its burst gain is 0.0000 and its final genome is the stone itself, with the same utility and size.
That same genome is the apple tile of the 2,000-generation gallery (generation 1,441, 25 nodes, 50 edges). The gallery caption at L672 lists eight clear or suggestive tiles and says the rest "would not be named by a viewer without the label". The apple is among the rest. So one caption denies the recognizability that L494 and L907 assert.
The mushroom comparison is not matched on learning. After fine-tuning, the sparse graph leaves 32.1% of the edit error (0.00351 of 0.01093). The dense evolved network leaves 2.4% and the dense twin 0.55%. A network that makes little of the requested change drifts little. L488 states this caveat for the heroes, but L494 does not state it for the mushroom.

Fix: Call them three archive genomes labeled eye, apple and mushroom, say that the apple is unrefined, and print the residual edit error beside the drift or compare at matched in-mask error.

What would show this finding wrong: A matched-edit comparison in which the mushroom's sparse graph still drifts about 18 times less than its twin.

### P1-E-13. The skull jump's 'succeeds (+0.038)' exceeds all ten of the paper's reruns, and the +2% symmetry average hides a 12% fall

Severity low; new. Where: P1 L681, 683, 685, 698-702, 724, 919. Data: outputs/paper1/phase11_exaptation/budget_matched/summary.json (rows, treatment_final_u_detail_eot), outputs/paper1/phase11_exaptation_heldout_b32/summary.json

Claim: "human face pushed to skull ... succeeds (+0.038)" (L919); "Output symmetry energy changes little on average (+2%)" (L685)

Evidence: The +0.038 comes from one burst seed. The paper's own ten reruns of the same burst average 0.0174 with SD 0.0131. Their maximum is 0.0373 and one ends below zero. Under the held-out critic the mean is -0.0096, and 2 of 10 are positive.
The +2% is the mean of five percentage changes: +40, 0, +112, -73 and -69. The mean energy in the paper's own table falls from 1.323 to 1.163, which is -12%.
L683 reports that direct search ends positive in 41 of 50 runs. It does not report that the bursts end positive in 49 of 50, the one respect in which they are ahead on their own critic.

Fix: Give the ten-seed mean and range for the skull jump, report the 12% fall in mean symmetry energy or no average at all, and add the 49 of 50.

What would show this finding wrong: Different per-seed values in the stored rows, or symmetry values in Table tab:exaptation_8run other than those printed.

### P1-E-14. Small errors in the assigned tables, captions and appendix text

Severity low; new. Where: P1 L275, 306, 318, 330, 377, 622 and 633, 642, 915, 960

Claim: "Breadth does not grow steadily" (L642); skull is the closest concept "for exactly one" (L330); "1.2 to 1.9x" (L915); "The eight most diverse high-margin genomes" (L377)

Evidence: L642: the sentence compares a ViT-B/32 run at weight 1 with a ViT-B/16 run at weight 1.5. Within the one ViT-B/16 run the niche count is 45, 50, 57 and 59 at generations 500, 1,000, 1,500 and 2,000 (metrics.jsonl num_niches). It cannot fall, because the archive replaces an elite only with a better one.
L330: concept_counts_all gives two skulls among the 12,000 fixed-goal winners (seeds 42 and 4243). One of them has a positive margin.
L915: the four stored ratios are 1.17, 1.67, 1.87 and 0.86. The last is CLIP sensitivity against the broad search, where the fixed goal is lower.
L377: scripts/run_phase10_ablation.py takes the eight highest-margin niche leaders, one per concept. Nothing in the rule selects for diversity.
L960: the figure shows the top 12 of 37 niche leaders, not the twelve niche leaders.
L633: the dual-encoder row gives archive rank in the concatenated space, in bold, but spacing in DINOv2 space. Its spacing in the concatenated space is -0.729. The caption mentions only the rank.
L318: the text says the node count does not differ without the penalty. The stored edge count does by the paper's rule (49.0 against 42.7, 7/10, p = 0.047), and this is not mentioned.
L275: the 5.23 and 2.22 ratios are measured after the posterior has seen 8 noise and 8 blank images. Only the appendix says so.
L306: panel (b) plots float32 spacing, ending at -2.68 for ASAL where Table 1 prints -2.966. This was raised on 2026-12-20.

Fix: Correct each sentence or caption as stated.

What would show this finding wrong: The named keys or code lines showing other values than those quoted.

### P1-E. Checked and found correct

- tab:semantic_regimes: all rows match summary.json of semantic_emergence_10seed_f64. The win counts and p values quoted at L330 reproduce, except the skull count. The union counts 17, 19 and 13 and the largest pixel-error statement's scope were read; the pixel error itself is under not checked.
- tab:lens_ablation: every mean, SD, ratio and p value reproduces from phase5_10seed/summary_multiseed.json, including the DINOv2-space value 79.14 against 79.33 (p = 0.82).
- tab:scaling_2000: all rows reproduce. The float64 KoLeo values reproduce from the final checkpoints. The first 1,000 generations of the long run equal the short run on every logged field except timings. The nine new concepts, the five missing ones and ten of sixteen tiles born after generation 1,000 are right.
- tab:exaptation_8run: utilities, topology, novel maps and active-unit sweep values match phase11_exaptation/summary.json.
- tab:budget_matched and tab:budget_matched_heldout: all means, SDs, win counts, sign-flip p values and Holm values reproduce, including the 41 of 50.
- tab:picbreeder_basis: margins, ranks, achromatic shares, revisit rates and topology match. The sixfold revisit ratio is 44 against 7 winners, and most are real returns (31 against 6).
- tab:sanity: all ratios match sanity_report.json, and the neural selector's non-monotone decay is stated correctly.
- tab:orth_ablation: every printed row, win count and p value reproduces, including the circuit rows. The seed-42 cluster counts in the caption (3, 7 and 7 of 8) are stored.
- tab:ablations_5seed: all cells reproduce, the five shared seeds equal the ten-seed runs on every field except wall time, and the float64 spacing values reproduce from checkpoints for four of the five regimes.
- tab:withdrawn: the recomputed column is arithmetically right except the 1.2 to 1.9 range. The spacing and revisit rows are superseded by the controls.
- Sparse-twin appendix: 36.0 +- 7.0 dB, two at parity, 0.233 against 0.191 (9/10, p = 0.006), 0.0105 against 0.0129 (6/10, p = 0.46), and the selector sweep comparisons reproduce.
- Second factorial, L496-498: all p values, Holm values and 90% intervals reproduce from per-seed cell means. Two drift genomes were excluded for float32 conditioning, as the design note records.
- Random-network twins, L500: 22 of 50 admissible, 12.9 against 94.7 maps, and the symmetry and forgetting comparisons reproduce. The denominator is the lead's item P1-e.
- Table 1 late-revisit counts 4, 1, 649, 94, 7, 14 and 1,325 reproduce from the stored archives with my own code.
- Hero run, L320: rank 93.63, no revisits at a 20-generation gap, 27.1 nodes and 63.2 edges are right, as is the score decline from 1.35 to 0.19.
- The statistics quoted from the clone-free, shift-penalty and cyclic-forgetting documents match their stored analysis.json files where I opened them.
- Figure captions for the hero lineage, the cascading gallery, the burst panels and the 2,000-generation gallery match what is drawn, apart from the points in the findings.

### P1-E. Not checked

- Whether the no-score arm still collapses with elite copies barred. This needs new runs; deduplication after the fact can mislead.
- The CLIP-space revisit rate of the pure-novelty arm. Its archives store DINOv2 embeddings only.
- The pooled output-symmetry values in tab:exaptation_8run and tab:picbreeder_basis. The summaries hold the older channel-mean values, and the pooled ones appear only in docs/audit-verification_2026-12-15.md. I did not re-render the genomes.
- The largest layerization pixel errors quoted in the appendix (5.0e-5 and 1.4e-5), beyond the burst file where 1.4e-5 is confirmed.
- Whether the held-out critic's zero is meaningful. I could not load CLIP to score images that people recognize.
- Recognizability beyond my own look at the ten figures.
- The float64 KoLeo of pixel surprisal in the five-seed table. Its stored archive is in pixel space; I read the value from the audit record.
- The hero twin table and the selector table beyond the values used above, since other reviewers cover them. I did not retrace the four-times-wider control.
- The efe-offspring, lineage-heritability and rff-saturation numbers beyond reading the documents. I did not recompute them from the logs.
- The first factorial beyond the pilot's stored verdict and the medians in its design note.

## P2-E. Paper 2, evidence and statistics

The tables are transcribed correctly, but most positive claims in the abstract do not follow from them. The Track 1 forgetting ratios vanish when networks are compared at equal adaptation; the paper's own ten-seed run measured this and the paper does not report it. Fixed-Goal evolution shows the same novel-map and symmetry signature, the random nulls in Tracks 2A and 2B had about 70 and 6 times fewer evaluations than the evolved arms, and the Deepity Cure, the ISTA rate and the Matryoshka orthogonality restate the gate, the encoder and the dictionary. H3 and H5 meet their registered refutation clauses but are scored Mixed and Partial. What stands: lossless ports, fewer novel maps and lower PCA energy of sparse evolved nets than of their dense twins, higher revisit under online whitening, and the breadth leads of Raw Unwhitened and of Flat branching. On the 38 dB cutoff: it changes no verdict I could test; the faults in the parity rule are the "or", the gate on means and the uncounted exclusions, not the number (finding 11).

Recommendation: major revision.

### P2-E-1. The Track 1 forgetting advantage disappears at matched adaptation, in the same ten-seed run the paper cites

Severity critical; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 359-361, 374, 376, 652, 660, 663. Data: llm_efe_picbreeder/outputs/paper2/phase1_track1_10seed/summary.json, key teachers.<teacher>.stage2_controls.matched_adaptation.conditions.compat_concept_adam; tables in PHASE1_TRACK1_REPORT.md of the same folder, lines 307-356 and 716-765

Claim: "lower Adam forgetting 2.29x-3.82x below Dense SGD Twins and 2.13x-4.82x below Dense UFR+X (5/5)"; line 376: ten seeds give "2.35x and 3.54x, all 10/10"

Evidence: This completes established item P2-b. The run swept 6 learning rates and 7 step counts per port and stored off-target interference at equal target-error removal. I recomputed the lower frontier and it reproduces the report. Sparse net against its own SGD twin at 25/50/75% removal. Gemma-3: 2.03e-4 vs 2.10e-4 (sparse better on 5/9 seeds, p=0.77), 1.37e-3 vs 1.65e-3 (4/9, p=0.46), 4.81e-3 vs 5.04e-3 (4/8, p=0.70); ratios 1.03, 1.21, 1.05. Gemma-2: 7.44e-5 vs 6.51e-5 (4/10, p=0.16), 6.27e-4 vs 5.89e-4 (6/10, p=0.69), 2.27e-3 vs 2.10e-3 (4/9, p=0.70); ratios 0.87, 0.94, 0.92. Against UFR+X the ratios are 1.17, 1.25, 0.96 (Gemma-3) and 1.75, 1.03, 0.97 (Gemma-2), all p>=0.066. The first five seeds alone show no lead either (Gemma-3 against its twin: 3/4, 1/4, 1/4). The published ratios come from a fixed schedule on which the sparse net learns less: residual target error at five seeds is 0.284 vs 0.115 (SGD twin) on Gemma-3 and 0.370 vs 0.258 on Gemma-2. The registered H4 clause "fails to beat both Dense SGD and Dense UFR+X (>=4/5)" is met on the matched numbers for both teachers. The words "matched adaptation" do not occur in main.tex.

Fix: Print the matched-adaptation table. Remove the forgetting ratios from the abstract, scorecard and conclusion, or label them as fixed-schedule numbers that disappear at equal adaptation.

What would show this finding wrong: Matched curves in which the sparse net has lower interference than both its SGD twin and UFR+X on at least 8 of 10 seeds at each adaptation level.

### P2-E-2. Fixed-Goal evolution shows the same signature, and no arm isolates sparsity

Severity high; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 91, 343-372 (Table 1), 374, 376, 652, 660. Data: llm_efe_picbreeder/outputs/paper2/phase1_track1/summary.json and phase1_track1_10seed/summary.json, keys teachers.<teacher>.per_seed.{cascading_efe,fixed_goal}

Claim: Evolved EFE circuits "use 3.23x and 5.38x fewer novel internal maps (5/5)" and cut PCA symmetry energy by 60%; line 660 offers Track 1 as support for goal-free evolution

Evidence: Five seeds, EFE against Fixed-Goal sparse nets. Gemma-3: novel-map fraction 0.294 vs 0.245 (EFE lower on 4/5 seeds, but its mean is higher because seed 256 is 0.75; p=1.0), PCA energy 0.320 vs 0.283 (3/5, p=0.875), Adam forgetting 0.00520 vs 0.00521 (3/5, p=0.94). Gemma-2: 0.174 vs 0.399 (3/5, p=0.25), 0.292 vs 0.209 (1/5, p=0.44), 0.00145 vs 0.00522 (5/5, p=0.0625). Fixed-Goal against its own SGD twin has 4.00x and 2.29x fewer novel maps and 2.72x and 3.11x lower PCA energy, all 5/5. At matched adaptation in the ten-seed run Fixed-Goal nets interfere less than EFE nets at every level: Fixed-Goal/EFE is 0.54, 0.52, 0.51 on Gemma-3 (EFE better on 2/8, 2/8, 0/7 seeds; p=0.016 at 75%) and 0.30, 0.44, 0.75 on Gemma-2 (1/6, 1/6, 1/4). In EFE's favor, on Gemma-2 at ten seeds it leads on novel maps (0.190 vs 0.339, 6/10, p=0.043) and fixed-schedule forgetting (8/10, p=0.045), both uncorrected, while Fixed-Goal leads on PCA energy (8/10, p=0.066). The plan's Phase 1 go rule requires EFE to beat Fixed-Goal on novel maps and PCA energy on at least 4/5 seeds. Table 1 prints Fixed-Goal only for Fact(r). There is no unevolved random sparse graph and no random mask of equal density, although line 91 says the companion paper traced this signature to the sparse graph. Caveat: with the parity filter the five-seed Gemma-3 novel-map values are 0.176 vs 0.251 on three seeds, so at five seeds the registered clause fires only without the filter.

Fix: Add Fixed-Goal rows for every metric to Table 1, add an unevolved size-matched random sparse arm, and attribute the signature to sparse graphs until that arm says otherwise.

What would show this finding wrong: EFE beating both Fixed-Goal and a size-matched random sparse graph on novel maps and PCA energy on at least 8 of 10 seeds on both teachers.

### P2-E-3. The random nulls in Tracks 2A and 2B received a small fraction of the evolved arms' budget

Severity high; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 430, 435, 447-448, 455 (Track 2A) and 790, 795, 802, 819, 823 (Track 2B). Code: llm_efe_picbreeder/configs/phase6_track2b_dsl_l8.yaml:92; scripts/run_phase6_track2b_dsl.py:2183; scripts/run_phase3_sae_eot_ablation.py:1707-1710 and 1970-2044

Claim: Track 2B: "5 matched seeds, exact 2,176-eval / 4,352 V=2-pass parity" and "1.92x more niches than Null"; Track 2A: "12.0 Random Null [3.25x]" and "9.2 Pure Epistemic [4.24x]"

Evidence: Track 2B: random_null_samples_per_seed is 384, and the null run files store total_evals 384 against 2,176 for the other arms, 5.7 times fewer. The emergence result is 9.2 vs 4.8 niches. The caption lists "parity gates" as passed, but that gate covers only Cascading, Flat and Direct. The 1.00 niche of the Direct arm follows from its single target, so "5/5 against both" includes one comparison won by construction. Track 2A Phase 3: the null draws one random text per elite of the Full archive (103 texts at seed 42, 100-108 over seeds), while Full spends 7,200 evaluations filling a niche archive. The only hint is the word "matched-size" in line 430. Pure Epistemic niches are counted on a 64-entry frontier pool; its native niche count is 0. A stored companion count of distinct valid texts, valid_text_clusters_v5, is not reported and does not favor Full: 70.2 +/- 6.9 vs Null 76.8 +/- 10.0 (Full higher on 1/5, p=0.125), No-EoT 74.4 +/- 9.3, Naive Z-Score 163.2 +/- 35.8 (Full higher on 0/5).

Fix: Rerun both nulls at the full evaluation budget with the same archive admission rule. Until then state 384 and about 103 samples in the captions, drop the parity wording for the null, and report the text-cluster counts.

What would show this finding wrong: Null run files with total_evals of 2,176 (Track 2B) and 7,200 (Phase 3), or full-budget nulls that still leave niche ratios of about 1.9x and 3.3x.

### P2-E-4. The Deepity Cure result is the perplexity gate scoring two different generators

Severity high; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 462, 467, 474-477, 522, 650, 660. Code: llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py:1009 and 1157-1159. Data: outputs/paper2/phase3b_deepity_cure_l8/runs/*.json

Claim: "Our three-part Deepity Cure raises valid niches from 0.0 to 56.8-67.4"; line 660: "semantic coherence needs more than a perplexity ceiling"

Evidence: A niche is valid only if its margin is positive and R_nat is 0, which needs NLL between 1.6 and 4.2. Mad-Libs text has mean NLL 6.0 and 0.0% of its evaluations pass; samples from gemma-3-270m have NLL 3.3 and 84-87% pass. The 0.0 is therefore set by the gate before selection acts. The tight Mad-Libs archive is empty at every generation of all five seeds, so its printed eRank 5.88, revisit 0.473 and archive NLL 6.02 describe a fallback pool, and the statement that tightening "raises revisit" has no archive behind it. The Top-8 detail of 0.000 is the default for an empty list; the stored ungated value (top8_u_detail_v5_raw) is 0.586 +/- 0.027 for the loose reference. New since the earlier review: under the loose 6.5 audit the loose reference keeps 11.4 +/- 2.1 niches (14, 11, 13, 10, 9; key valid_niches_v5_loose65), but line 522 quotes only the tight arm's 4.6 and the ratios 12.3x and 14.7x. Against the reference the ratios are 5.0x and 5.9x. No arm samples the mutator without selection, and the factorial that is coded was not run (the report says "Not analyzed; arms not run"). Line 660 draws a conclusion about coherence from a perplexity count, although no coherence was measured in the rerun.

Fix: Describe the result as a change of generator. Print the 11.4 niches and the 5.0x and 5.9x ratios, add an arm that samples the mutator without selection, and remove the coherence statement until the blind audit exists.

What would show this finding wrong: An unselected gemma-3-270m arm at 1,200 evaluations that yields far fewer valid niches than 57-67, or a blind audit showing that the coherence of the evolved text exceeds that of unselected mutator text.

### P2-E-5. The ISTA check cannot fail when the encoder already fires, and it passes every control

Severity high; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 467, 474-477, 524, 614, 633, 650, 653, 805. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:198 and 261. Data: outputs/paper2/phase3b_deepity_cure_l8/runs/phase5_audits.json, key ista

Claim: The cure "grounds 100.0% of peak tokens under ISTA"; line 524 presents this as an answer to an out-of-distribution bottleneck

Evidence: The check starts from the encoder's own code at the token where the target feature fires most. It then takes five steps of size eta = min(0.2, 0.95/||W_dec||^2), stored as effective_lr = 0.002289. Five steps lower an active code by at most 5*eta*(|<r,d_k>| + lambda), that is 0.0114 times the gradient size. The verification rule is retention of at least 0.5, so failure needs an average gradient above 43.7 times the activation. The check therefore returns whether the encoder already fires. The controls agree: loose Mad-Libs 100.0%, Random AST Null 100.0%, every Track 2B arm 100.0%. The 95.0% for JumpReLU is 4 of 80 elites whose target feature is zero at the peak token (per-seed rate 15/16 on four seeds, code cosine about 0.937). A second stored variant on mean-pooled codes (mean_pooled_5seed.verified_concept_rate) gives 36.3% for Cascading, 41.3% for Flat and 31.3% for Mad-Libs. The paper does not report it.

Fix: Remove ISTA from the abstract, scorecard and tables as evidence of grounding, or start from a zero code, iterate to convergence, and show a control text set that fails.

What would show this finding wrong: A control arm whose encoder fires at the peak token but whose peak-token ISTA rate is well below 100% with the stored step size and step count.

### P2-E-6. The proposition library's drift of 0.112 is a metric artifact, and its cause is known

Severity high; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 486, 495-498, 518, 524, 653. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:824-834 and 714; scripts/run_phase3b_deepity_cure.py:1468-1487. Data: outputs/paper2/phase3b_deepity_cure_l8/runs/phase5_audits.json, key continual_edit.per_seed

Claim: Abstract: "the proposition library's continual-edit drift (0.112) is higher than LoRA, GCG, and direct-evolution baselines"; line 524: "we have not determined the cause of the measured drift"

Evidence: The code reports torch.maximum(art_diff_abs, lib_diff_abs). In all 25 stored edit steps the library part is exactly 0.0, and so is library forgetting. The reported delta_unrel_mean equals artifact_offdiag_unrel_mean on 25 of 25 steps. So 0.1115 is how much the edited sentence's own scores on other concepts change when a neutral seed sentence is replaced by a finished elite. LoRA's 0.0568 is the change of nine other concepts on their own probe texts, a different quantity, so the 0/5 ranking compares unlike things. Other library entries are separate strings and are untouched by construction, contrary to line 524; the like-for-like test is therefore empty. The target gain of +0.765 is the score of an elite from 1,200 earlier evaluations (0.93-0.99) minus that of a neutral sentence, not an edit made in the benchmark. The "Held-Out NLL Drift" column averages the edited sentence's own NLL with a corpus NLL. For the library the corpus half never moves (3.373 before and after). For LoRA the column reads -1.10 while its corpus NLL rises from 3.54 to 3.65. PUBLICATION_ROADMAP.md item 2.2 already records the maximum as the cause.

Fix: Report the two parts in separate columns, report corpus NLL alone, delete the ranking against LoRA, GCG and Direct from the abstract, table caption and scorecard, and replace "not determined" with the cause.

What would show this finding wrong: Any stored edit step with a nonzero library_other_niche_drift_mean, or one where delta_unrel_mean differs from artifact_offdiag_unrel_mean.

### P2-E-7. The Matryoshka orthogonality and absorption wins restate dictionary properties and firing rates

Severity high; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 584, 589, 608-616, 633, 650. Data: llm_efe_picbreeder/outputs/paper2/phase5b_tier2_and_horizon_l8/runs/prep_meta.json (exp_b banks) and the exp_b run files. Go rule: scripts/run_phase5b_tier2_and_horizon.py:2688-2705

Claim: Matryoshka SAEs "beat 16k JumpReLU 5/5 on niches (1.56x), decoder orthogonality (1.33x), and evolved-text absorption (1.20x)"

Evidence: (a) Orthogonality. The 128-concept banks already differ before evolution: mean |cos| 0.0198 vs 0.0245 and max 0.4452 vs 0.4715. The "discovered" values are the same matrices restricted to occupied rows, so this is one comparison, not five. The paper concedes this only for the maximum. (b) The 3.62x cut in high-overlap pairs rests on counts of 1,2,2,2,1 pairs vs 2,4,2,3,1 (means 1.6 vs 2.4); the rest is the larger denominator. (c) Absorption. P(b|a) of 0.270 vs 0.323 follows the base firing rate: active niches per elite over occupied niches is 0.199 vs 0.233, a ratio of 1.17. Divided by that rate, containment is 1.360 vs 1.387 (Matryoshka lower on 3/5, p=0.44). Independent random firing at the two stored rates gives ratios of 1.13-1.21 in my simulation; the paper reports 1.198. On shared WikiText texts the sign reverses, 0/5, as the paper says in line 633 but not in the abstract. (d) The dictionaries also differ in width (32k vs 16k), activation rule, input centering and concept bank, and there is no non-nested 32k control, so even the niche lead cannot be assigned to nesting. (e) The pipeline's "go" needs only decoder-cosine or Jaccard wins plus 30 niches, so a fixed dictionary property can grant it. JumpReLU transfers better on both unseen models (0.857 and 0.883 vs 0.779 and 0.821), which the abstract omits.

Fix: Keep the niche count as the only evolution result. Report the bank cosines once as a dictionary property, normalize containment by the base rate, and add a non-nested 32k dictionary before crediting nesting.

What would show this finding wrong: Base-rate-normalized containment lower for Matryoshka on 5/5 seeds, or the same gaps against a non-nested BatchTopK 32k dictionary with the same concepts.

### P2-E-8. H3 and H5 meet registered refutation clauses but are scored Mixed and Partial

Severity high; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 524, 630, 642, 651, 653, 795, 809. Plan: vault: docs/research/2026-12-06-llm-latent-picbreeder/00_MASTER_RESEARCH_PLAN.md lines 299-309 and 317-321

Claim: Caption, line 642: "reporting both supported mechanisms and refutations under our pre-registered kill criteria"; H3 "Mixed"; H5 "Partial"; Track 2B "conditional go (5/6)"

Evidence: H3 is registered as refuted if Cascading fails to beat Flat on Top-8 detail on at least 4/5 seeds, or if burst retention is below 85%. At 1,200 evaluations Cascading wins 1/5 with 65% retention, so both clauses fire. At 3,600 it wins 3/5, so the first clause fires; 86.7% retention also misses the registered 90% target. H5 is registered as refuted if LoRA-SFT or Direct matches or beats the library on unrelated drift. On the paper's own numbers both do, 5/5. If the drift metric is set aside as an artifact, the clause was not tested, which is not "Partial" either. The Track 2B go rule requires Fact(r) above both the random and the direct baseline. The paper's table labels this row "Kill Gate" and prints FAIL against the null (0.197 vs 0.289), yet the abstract says conditional go. Two departures from the plan are not disclosed. The H3 budget was 17,760 evaluations per run and was never run. The held-out models were Llama-3.2-1B and Qwen2.5-1.5B; neither name occurs in main.tex, and Pythia-160M and GPT-2 replaced them. H1's kill and the ten-seed H4 no-go are reported correctly.

Fix: Score H3 as refuted at both horizons and H5 as refuted or not tested, report Track 2B as failing its registered go rule, and list the budget and model substitutions beside the scorecard.

What would show this finding wrong: A dated amendment to the plan, made before these runs, that changes the H3, H5 or Phase 6 criteria, the budget or the held-out models.

### P2-E-9. The transfer result is not shown to exceed the Mad-Libs control on shared concepts, and its p values are mislabeled

Severity medium; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 84, 486, 500-509, 518, 524, 653. Data: llm_efe_picbreeder/outputs/paper2/phase3b_deepity_cure_l8/runs/phase5_audits.json, per_concept_summary of the cross-family audits

Claim: Cured propositions "transfer to unseen Pythia-160M and GPT-2 backbones above Mad-Libs"; column "Exact Perm. p" = 9.999e-5

Evidence: The unit is the elite: 79 texts pooled over five seeds covering 39 concepts, and two concepts come from all five seeds. The p value is a Monte Carlo sign-flip with 10,000 draws that flips elites independently. It is neither exact nor a permutation test, and all six rows, Mad-Libs included, sit at the same floor. It tests z above zero, not the difference from Mad-Libs. Flipping whole concepts keeps z>0 for the cured arms (p about 5e-5) and for Mad-Libs on GPT-2 (9e-4), so positive transfer itself holds. The advantage over the control does not hold after matching. On the 16 concepts that Cascading and Mad-Libs share, AUROC is 0.821 vs 0.773 on Pythia (p=0.38) and 0.786 vs 0.754 on GPT-2 (p=0.60). For Flat on 15 shared concepts it is 0.790 vs 0.768 (p=0.71) and 0.756 vs 0.737 (p=0.78). Weighted by elite instead of concept, Mad-Libs scores 0.814 and 0.796, not 0.744 and 0.676. The abstract quotes 0.850 and 0.864 without the control. GPT-2 never scored text during evolution, but it is the Tier-0A model of the pre-flight table, so "strictly unseen" needs a qualifier.

Fix: Report the control beside the AUROCs in the abstract, compare arms on shared concepts with concept or seed as the unit, rename the p column to Monte Carlo sign-flip, and store per-seed values.

What would show this finding wrong: A concept-matched or seed-level comparison in which the cured arms beat Mad-Libs with an interval that excludes zero on both models.

### P2-E-10. The observer table drops the registered archive metric, which contradicts the text, and the judge arm is not a replication of VLM-Picbreeder

Severity medium; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 401, 411-417, 423, 425, 649. Data: llm_efe_picbreeder/outputs/paper2/phase2_observer_l8. Code: src/llm_efe_picbreeder/observer/baselines.py:1208-1316; configs/phase2_observer_ablation_l8.yaml:21; plan line 317

Claim: Raw Unwhitened's "archive is more duplicate-heavy (Winner KoLeo = -8.43)"; the judge arm is "replicating Earle et al." and "reproduces VLM-Picbreeder mode collapse"

Evidence: H1 registers Archive KoLeo. The table prints Winner KoLeo instead, which is computed over 1,800 selected parents and counts repeated selection of one parent. The stored Archive KoLeo says the opposite of the text: Raw -1.111 vs Full -1.185, with Raw better on 4/5 seeds. ASAL is also better than Full (-1.142 vs -1.185, 4/5). The text cites Winner KoLeo wins over ASAL and Raw but omits that Online Whitening beats Full on the same column 5/5 (-2.991 vs -3.391), and that ASAL beats Full on Top-8 detail 5/5 (0.946 vs 0.932). New detail on the judge: it is the frozen base teacher google/gemma-3-1b-pt, scored by a one-token Yes/No log-probability margin with a 16-item history cut to its last 384 tokens. In 4 of 5 seeds the final prompt sits at that cap, which removes text from the start, where the rubric sentence is. Earle et al. (arXiv 2605.23908) use gemini-2.5-pro as the default agent with a context length of 1. They report common mode collapse at context 0 and only possible auto-sycophantic loops at context 10. The 58.9x revisit ratio therefore describes a 1B base model used as a judge.

Fix: Add the Archive KoLeo column, correct the duplicate-heavy sentence, state the Online Whitening and ASAL wins, and describe the judge as a Gemma-3-1B base log-probability judge rather than a replication.

What would show this finding wrong: Stored Archive KoLeo with Full above Raw on at least 4/5 seeds, or judge runs made with an instruction-tuned or frontier model.

### P2-E-11. The parity rule is misdescribed and its exclusions are not counted; the 38 dB value itself matters little

Severity medium; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 298, 341, 349, 374. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/stage2_controls.py:33-57; scripts/run_phase1_track1_ufr.py:821; diagnostics/layerize_dag.py:655-676. Data: key stage2_controls.port_parity in both Track 1 summary.json files

Claim: Twins are trained "strictly to behavioral parity (R^2 >= 0.99 or PSNR >= 38 dB)"; line 374: the filter "drops ports whose twin misses R^2 >= 0.99"

Evidence: What the code applies: the per-port filter needs R2>=0.99 AND PSNR>=38 dB for both twins. The parity gate instead uses mean R2>=0.99 OR mean PSNR>=38 dB. Gemma-2 passes that gate only through PSNR (mean R2 0.961, mean 45.9 dB), although one of its SGD twins has R2 = -0.0001 at 25.0 dB. Table 1 and the abstract use all 30 ports. The filter drops 7, 10 and 13 of 30 ports at five seeds (Gemma-3, Gemma-2, torus), and 9, 20 and 28 of 60 at ten seeds. No count is printed. 4, 6 and 12 of the 30 ports fail even the printed "or" rule. What 38 dB means: an RMSE of 0.0126 on a [0,1] output. It equals R2=0.99 only when the output SD is 0.126, and the evolved fields have SDs from 0.04 to 0.41, so PSNR alone is too weak for flat fields. The plan registered a band of 38-42 dB (line 82), and the code took its loosest end. How much it matters: with R2>=0.99 kept, the PSNR clause alone removes 4 of 90 ports at five seeds and 13 of 180 at ten. Ports kept at cutoffs none/34/38/42/46 dB are 25/24/23/19/8 (Gemma-3), 21/20/20/16/7 (Gemma-2) and 18/18/17/11/5 (torus). Twins stop training once they reach 43 dB and R2 0.999, so a cutoff above 43 dB removes twins that stopped by design. The registered Gemma-3 no-go clause (Fixed-Goal/EFE novel-map ratio at most 1.3) fires with the filter (1.263), with no filter (0.935), and with the PSNR clause dropped (at most 1.19, by bounding the two readmitted ports).

Fix: Write "and", state that the filter is per port and the gate is on means, print the excluded counts, show the main Track 1 rows with and without the filter, and give the reason for 38 dB or use R2>=0.99 alone.

What would show this finding wrong: Code that applies "or" per port, or a verdict that changes when the PSNR floor moves between none and 38 dB.

### P2-E-12. The "WikiText-2 mean NLL of 3.82" is the mean over eight hand-written sentences

Severity medium; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 462, 518, 766. Code: llm_efe_picbreeder/scripts/run_phase0_sanity.py:75 and 991; scripts/run_phase3b_deepity_cure.py:2069. Data: outputs/shared/phase0_sanity_gemma3_1b/summary.json, tiers[0].gate2_trap.structured_nll_mean

Claim: "Gemma-3-1B's mean WikiText-2 NLL of 3.82 in the registered pre-flight run"; "a tight WikiText-calibrated bandpass"; table row "Mean WikiText NLL 4.59 / 3.82"

Evidence: The stored 3.8165 is eval_nll[:8].mean() over STRUCTURED_CONCEPTS_8, eight sentences written into the script (for example "Accretion disks surrounding supermassive black holes heat infalling plasma..."). The GPT-2 value 4.5883 is the same quantity. Neither pre-flight summary contains a WikiText NLL. The only stored Gemma-3-1B value on WikiText is 3.373, over 16 validation passages (corpus_held_out_nll_before in phase5_audits.json). On that value the tight gate at 4.2 lies 0.83 nats above WikiText, not 0.38, and the loose cap at 6.5 lies 3.1 nats above, not 2.7. The cured text at 3.3 sits at the WikiText level, not half a nat below it. Panel A of the cure figure draws 3.82 as a hard-coded "WikiText-2 Mean" line. The Mad-Libs result does not change, since NLL 6.0 fails either way. The Gemma-2 calibration in Phase 5B (3.257) does use WikiText passages.

Fix: Relabel the row, text and figure line as the mean over eight reference sentences, and measure the mean NLL on the 512 held-out WikiText passages if the gate is to be called WikiText-calibrated.

What would show this finding wrong: A stored Gemma-3-1B NLL over WikiText-2 passages equal to 3.82.

### P2-E-13. Track 2B stores two unfavorable results that the paper omits

Severity medium; new. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 795-810, 819, 823. Data: llm_efe_picbreeder/outputs/paper2/phase6_track2b_dsl_l8/runs/*.json, keys metrics.lag10_revisit_rate and metrics.v5_trace_only_top8_u_detail. Code: scripts/run_phase6_track2b_dsl.py:888-892

Claim: Track 2B "passes zero-template emergence"; niches are "Trace-Only identical"

Evidence: Lag-10 revisit under the same frozen whitened BatchBALD observer is 0.859 +/- 0.040 for Cascading, 0.897 for Flat and 0.950 for Direct. Track 2A calls 0.666 mode collapse when the LLM judge produces it. The table has no revisit row, although it prints a Vendi score of 1.36 for 9.2 niches. Second, when the model sees only the execution trace, Top-8 detail is 0.261 +/- 0.049 for Cascading against 0.299 +/- 0.012 for the null (Cascading higher on 2/5). The printed lead of 0.765 against 0.504 therefore needs the program source text, not its execution. "Trace-Only identical" counts elites whose trace has a positive margin on any concept; it does not check that the trace evokes the concept of its niche.

Fix: Add rows for lag-10 revisit and trace-only detail, define the trace-only niche count, and require the trace to evoke the niche's own concept.

What would show this finding wrong: Run files with a Cascading revisit rate near the Track 2A value of 0.01, or trace-only detail above the null on at least 4/5 seeds.

### P2-E-14. Several method constants and run times do not match the runs

Severity low; raised earlier, still in text. Where: vault: manuscripts/llm_efe_picbreeder/main.tex lines 182, 262, 287, 401, 423, 584. Configs in llm_efe_picbreeder/configs; data in outputs/paper2/phase2_observer and phase2_observer_l8

Claim: p=1024; K_cand=16; branching every 5 generations; "3x horizon"; 265.88 min; "986.5 s vs. 602.0 s"

Evidence: The RFF dimension is 512 in Track 1 (tier1_gemma3_1b_track1.yaml:60) and 256 in Track 3 (phase7_shared_bridge.yaml:62). K_cand is 12 in Phase 3B and in Phase 5B Experiment B. The branch interval is 4 in Phases 3B and 5B. New: the "3x horizon" also raises the population from 24 to 36 and the burst population from 12 to 24, so Flat generations go from 50 to 100, a factor of two. At 1,200 evaluations the longer Flat run already has 71.6 live niches. New: the observer run times come from the superseded phase2_observer folder. The folder that supplies the table values (phase2_observer_l8) gives 184.13 min in total and 690.2 s against 412.7 s, so the judge is 67% slower, not 64%.

Fix: Add a per-phase table of constants, call the longer run 3x evaluations at 1.5x population and 2x generations, and take the run times from phase2_observer_l8.

What would show this finding wrong: Config files or run fingerprints of the reported runs that show p=1024, K_cand=16, interval 5 and population 24 throughout.

### P2-E. Checked and found correct

- Observer table (tab:observer): every printed mean and SD reproduces from outputs/paper2/phase2_observer_l8. The 3.70x and 58.9x revisit ratios and Raw Unwhitened's 5/5 lead on eRank, Vendi and niches also reproduce.
- SAE and EoT table (tab:sae_eot): all values, win counts and p values reproduce, including the false-positive rate of 4.24% against 3.34% that goes against the hypothesis.
- Deepity Cure table: all printed values reproduce from the run files; the 101.45 min total matches the stored total wall time. The problem is what the numbers mean, not their transcription.
- Continual-edit and transfer tables (Panels A and B): all printed means, SDs, win counts and AUROCs reproduce.
- Scale-up table: means, SDs, wins, intervals and p values reproduce for both experiments. Flat's niche lead (90.0 against 77.6, 5/5) is real, and the detail comparison is a draw as stated.
- Track 2B table: niches, detail, eRank, Vendi, Fact(r), Stitch figures and AUROCs reproduce. The paper discloses that Pythia transfer is not significant (p=0.12) and that the null has the highest AUROC.
- Digitization-cliff table: the five printed steps match the stored sweep, and the executed output is identical at all 11 steps. The two omitted steps I checked (0.546 and 0.434) are also non-monotone.
- Pre-flight table: values match the stored summaries except the label of the NLL row. The Gate 4 latency failure is reported as a no-go.
- Track 1 headline ratios at five and ten seeds (3.23x, 5.38x, 4.09x, 4.95x, -58.7%, -54.3%, 2.35x, 3.54x) and the torus reversal at ten seeds reproduce as fixed-schedule numbers.
- Lossless ports: the stored maximum differences support the claim for all 90 ports.
- Registered outcomes reported as such: the H1 kill against Raw Unwhitened, the H2 no-go on fixed templates, and the ten-seed H4 no-go on Gemma-3.
- The bank size of 125 against the figure label 127 is disclosed in the caption, and the eight rerun figures match their captions.

### P2-E. Not checked

- What the random nulls would score at the full evaluation budget. I do not know; it needs a rerun.
- What unselected gemma-3-270m samples would score in the cure benchmark. No such arm is stored.
- Effect of a PSNR cutoff above 38 dB on the Track 1 metrics. Per-port metric values are not stored, only per-port parity values.
- Cross-family transfer by seed. Per-seed values are not stored, and Phase 5B stores no per-concept summary, so the shared-concept comparison covers Phase 3B only.
- Share of exact repeats behind the Winner KoLeo values. The embeddings are not stored.
- Checkpoint niche counts for Cascading in line 630 (58.5 and 70.6), which I saw only in the figure, and the 320.6 live MDL bits in line 823.
- Coherence of any archive text. No blind audit exists for the rerun, and I did not rate texts.
- Track 3 tables, Holm-adjusted values, proofs and the bibliography apart from Earle et al., whose full text I consulted through a page summary only.
- Whether the plan was amended outside the files I read. I found no amendment that changes the H3, H5 or Phase 6 criteria.

## P2-T. Paper 2, mathematics, and the active-inference framing of Papers 1 and 2

The Gaussian observer algebra, the constants of Theorem 1 (parts 1 and 2) and Theorem 3 (parts 1, 2, 3 and 5), the min identity in Theorem 4(2), and the Adam step sizes are correct. Theorem 2B, the last clause of Proposition 1, and Proposition 3(iii) are false as stated; each has a counterexample below. The framing does not hold: nothing in P2 is an expected free energy, the Principle of Representational Asymmetry is never stated in a form that could fail, and the Track 3 "EFE" arm is a supervised regression with a small novelty term. The code also shows two problems that no statement in the paper reveals: the "detail" score equals the margin and is saturated on the training views, and the noise in the information gain contains the naturalness penalty. On the author's question about 38 dB: in P2 the cutoff does not carry the two language-model results. The paper does misstate the rule, does not apply it to its headline rows, and has a torus forgetting ratio that depends on it.

Recommendation: major revision.

### P2-T-1. Theorem 2 Part B is false as stated, and the recomputation it rules out takes 0.12 s

Severity critical; raised earlier, still in text. Where: P2 lines 84, 95, 218, 401, 423, 693; code llm_efe_picbreeder/src/llm_efe_picbreeder/observer/baselines.py:606-960; data llm_efe_picbreeder/outputs/paper2/phase2_observer_l8

Claim: "an online-whitening no-go proof" (84). A refit "projects a previously saturated winner o* back into span{psi(z0)}^perp, causing a strict BALD increase ... and evolutionary revisit cycles"; "no fixed linear congruence ... can transport Lambda_t ... without O(t M_par p^2) full-history recomputation" (218).

Evidence: (i) The proof uses a history that holds copies of one winner only. Let the posterior also hold another winner at the new position z1. In the kernel limit with k(z0,z1) near 0, sigma^2(z0) = 1/(lambda + n0/sigma0^2) and sigma^2(z1) = 1/(lambda + n1/sigma0^2), so the BALD of o* falls whenever n1 > n0. Run with the repository's RffBlrObserver (p = 1024, d' = 128, stored bandwidths): 20 copies of o* at z0 and 40 copies of another winner at z1 give 0.0243 before the move and 0.0123 after. With o* alone the same move gives 0.0243 to 1.456.
(ii) Any two symmetric positive definite matrices are congruent. A = Lambda^(-1/2) Lambda_new^(1/2) gives A^T Lambda A = Lambda_new (checked, residual 5e-13). The proof also cites O(d'). For a rotation z -> Qz, rotating Omega with it leaves psi and Lambda_t unchanged (7e-16) and needs no history.
(iii) O(t M p^2) is the cost of one method. No lower bound is argued. Recomputing the posterior from 1,800 raw winners takes 0.12 s on one thread. The online arm refits 9 times in a 418 s run and already keeps the raw winners in memory (_archive_chunks, cap 4,096).
(iv) Nothing in the proof concerns selection, so "revisit cycles" is not derived. In the runs the online arm revisits 4.2% of winners. Its winners are spaced wider than the frozen arm's on 5/5 seeds (winner KoLeo -2.991 against -3.391; gate g3 stores winner_koleo_wins = 0). Line 423 quotes that metric against ASAL and Raw and omits this reversal.
Rated CRITICAL by the rubric because the abstract lists the proof as a contribution.

Fix: State two true results. For a history of copies of one winner, any refit with z1 != z0 raises its BALD, for every n >= 1. No function of Lambda_t alone returns the refit precision (docs/peer-review_2026-12-10.md, line 901). Delete "no-go", "revisit cycles" and the cost claim, or add an online arm that recomputes Lambda_t at each refit. Say in line 401 that the online arm keeps a stale Lambda_t.

What would show this finding wrong: A proof that BALD rises for every history containing o*, or an argument that rules out recomputation at 1,800 winners.

### P2-T-2. The Principle of Representational Asymmetry is never stated, and its registered test was refuted on one teacher

Severity critical; raised earlier, still in text. Where: P2 lines 84, 93, 295 (heading), 660; plan 00_MASTER_RESEARCH_PLAN.md section 5.3 (H4); data llm_efe_picbreeder/outputs/paper2/phase1_track1_10seed/summary.json (h4_verdict, teachers/*/per_seed)

Claim: "formalizing this transfer under the Principle of Representational Asymmetry" (84); a student "can acquire UFR internal geometry from an internally FER teacher" (93); the rerun "supports the Principle ... only in part" (660).

Evidence: The name occurs four times. The subsection it heads (295-330) defines the four criteria and the Adam proposition and never states the principle. The only statement, line 93, says "can acquire". No run can contradict that.
The testable version is the registered H4. Its kill clause includes "Fixed-Goal evolution matches UFR". The clause fired on Gemma-3-1B at ten seeds (h4_verdict: "NO-GO (REGISTERED H4 REFUTATION CLAUSE FIRED)").
Fixed-Goal evolution has no epistemic term, yet it shows the same signature against its own SGD twins. Recomputed at ten seeds for Gemma-3-1B and Gemma-2-2B: 4.40 and 2.71 times fewer novel maps (10/10 each) and 1.71 and 1.44 times less forgetting (9/10 each). The cascading EFE arm has 4.09, 4.95, 2.35 and 3.54.
On Gemma-2-2B the EFE arm is ahead of Fixed-Goal on novel maps (6/10, p = 0.043) and forgetting (8/10, p = 0.045), and behind on PCA symmetry (2/10, p = 0.066). All p values are unadjusted.
Paper 1 finds the reuse signature in random sparse graphs that were never evolved. Tracks 1 and 3 have no arm with a random teacher, drift selection or random graphs.

Fix: Replace it with a hypothesis that can fail. For example: students selected by the frozen teacher have fewer novel maps than equal-size students selected by a random-weight teacher or by drift. Run that control, or remove the name from the abstract, line 295 and line 660. Report H4 as refuted on Gemma-3-1B and unresolved on Gemma-2-2B.

What would show this finding wrong: A sentence in Section 3 that states the principle with a measurable consequence, or a stored random-teacher or drift arm that lacks the signature.

### P2-T-3. The "detail" score that ranks the archive is undefined in the text, equals the margin, and is saturated on the training views

Severity high; new. Where: P2 lines 287, 291, 425, 599-600, 630, 651; code scripts/run_phase3_sae_eot_ablation.py:559, scripts/run_phase3b_deepity_cure.py:462, scripts/run_phase5b_tier2_and_horizon.py:768, src/llm_efe_picbreeder/engine/cascading_exaptation.py:335; data outputs/paper2/phase2_observer_l8/runs, outputs/paper2/phase3_sae_eot/runs (all under llm_efe_picbreeder)

Claim: Archive key (u_detail,EoT, margin_EoT, u_EoT); "a vague broad-margin silhouette with lower u_detail,EoT" (291); H3 is judged on Max, Top-8 and Top-16 "detail" (630, 651).

Evidence: P2 never defines u_detail or margin_EoT. Line 287 only says "Following" Paper 1, whose detail critic is a separate contrast of detail prompts against silhouette prompts. The Track 2A code computes u_detail(o;c) = s_c - max_a s_a^-, the calibrated activation of concept c minus the largest negative control. That is the margin of the same concept. In phase2_observer_l8, u_detail_eot equals margin_eot in 250 of 250 stored elites.
The concept part is at its ceiling on the two training views, which rank the archive and drive the bursts. In the 48 stored elites per regime of Phase 3 (fields composed_s_pos_v2, u_detail_v2), the full regime has mean s = 0.9993, with 40/48 at or above 0.999. The correlation of u_detail with s is -0.08. Its correlation with the remainder (negative bank plus view spread) is -0.999. The Random Mad-Libs Null saturates the same way (mean 0.998, 38/48).
So on these views "detail" ranks elites by how little they excite the negative controls. On the five-view audit s varies more (correlation 0.80).
Track 1 uses a different formula: 0.55 correlation + 0.45 tail alignment - max negative - bleed (concept_routing_dag.py, score_fields).

Fix: Define both scores for each track. Report s_c and the negative term separately. Repeat the H3 comparison with an unsaturated activation such as a_k/s_k^+ or its logarithm. Do not call the present quantity detail.

What would show this finding wrong: A code path in Phases 2, 3, 3B or 5B where u_detail differs from s_c - max_neg, or stored elites whose training-view s_c is spread well below 0.99.

### P2-T-4. The Track 3 "EFE" router is supervised regression on the teacher's outputs with a small novelty term

Severity high; new. Where: P2 lines 129, 530, 535-576, 660; code src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:1042-1044, 1298-1365, 1391; configs/phase7_shared_bridge.yaml (all under llm_efe_picbreeder)

Claim: "We evolve sparse modular neural concept routers via two-timescale Active Inference" (530); Direct NEAT is trained "without Active Inference exploration" (530); Goal-Free "Yes" for Tracks 1/2/3 (129).

Evidence: The parent score is z(prag) + lambda z(BALD). The pragmatic term is the two-split R^2 of the router's eight outputs against y_train, the calibrated SAE activations of the teacher, minus 0.0015 per connection. That is a fit to labels.
lambda falls linearly from 0.25 to 0.02 over 380 generations. If the two z-scores are uncorrelated, BALD carries 5.9% of the score variance at the start, 2.2% on average and 0.04% at the end. Four of the 14 parents and the final genome are chosen by the supervised score alone. The paper states neither the objective nor the weight.
The module has no burst and no second timescale.
The Direct NEAT control differs in five ways: BALD, connection cost (0.0015 against 0), incremental recruitment of concepts, two-split against full R^2, and Boltzmann against truncation selection. The 51% lower edge count and the lower Untouched-5 error cannot be assigned to active inference.
Line 660 lists this arm first among the evidence in favor of the principle.

Fix: Describe the arm as sparse multi-objective regression with a connection cost, a concept curriculum and an annealed novelty bonus. Give the objective and weights. Set Goal-Free to "No" for Track 3. Add arms that remove one component at a time, or drop the attribution.

What would show this finding wrong: A version of the run whose parent score does not use y_train, or an ablation in which lambda = 0 changes the forgetting result.

### P2-T-5. Nothing in P2 is an expected free energy, and "exact BALD" is the information gain about data that never exist; P1's title has the same problem

Severity high; raised earlier, still in text. Where: P2 lines 84, 110, 120-129, 139, 177-191; P1 lines 66, 88, 182, 221; code src/efe_picbreeder/observer/rff_blr.py; docs/efe-offspring-selector_2026-12-20.md

Claim: "an Active Inference framework ... executing exact rank-1 sequential BatchBALD" (84); "z-scored Expected Free Energy" (187); "conditional BALD information gain is exact in closed form" (182).

Evidence: (a) The score is lambda_epi z(I) + lambda_prag z(u). It has no outcome distribution with preferences, no expectation over outcomes and no policy. The exchange rate between the terms is set by each generation's spread, so it can rank against any free energy built from the same terms. Example: I = (1.00, 1.01, 1.02) nats and log-preference (5, 0, 0). Negative free energy is (6.00, 1.01, 1.02) and picks the first. The z-sum is (0.19, -0.71, 0.52) and picks the third.
(b) The formula in Eq. bald is the correct information gain for a hypothetical Gaussian Y with known noise, and it does not depend on Y. P2 never says what Y is or that it is never observed. The posterior means mu_{t,j} of line 182 exist nowhere in the code, which stores only precision and covariance. The quantity is a kernel leverage score on past winners. For the model of Eq. blr_model with m outputs, the information is m times Eq. bald.
(c) P1 says all of this at lines 88, 182 and 221. P2 does not, and Table 1 marks "Exact BALD: Yes" for both papers.
(d) P1's title still names the quantity that line 221 says the selector does not minimize. When an expected free energy was minimized as a test on 2026-12-20, 18,001 of 22,800 late winners were revisits.

Fix: Call the score a posterior-variance novelty score with a hand-set utility. Copy P1's two caveats (target never observed, correspondence interpretive) into P2 Section 3.1. State the factor m. Retitle P1.

What would show this finding wrong: A generative model over outcomes and preferences in P2 for which the implemented score is a monotone function of G.

### P2-T-6. Proposition 1 does not eliminate five failure modes; three survive the tanh unchanged

Severity high; raised earlier, still in text. Where: P2 lines 84, 245, 253, 697; code src/llm_efe_picbreeder/teacher/concept_curator.py:210, 296, 563; bank outputs/shared/phase0_sanity_gemma3_1b/whitening_and_concepts.pt (all under llm_efe_picbreeder)

Claim: The calibration is invariant, frequency-equalized and bounded, "eliminating all five failure modes of Theorem 3" (253); the bank is "resolving five LogSumExp and z-scoring traps" (84).

Evidence: The proof covers only the invariance, the value tanh(1) and the range. I evaluated the repository's score_calibrated at its run setting tau = 15 with M = 256.
Mode 3: ten duplicates at a = s+ gain 0.1533; ln(10)/15 = 0.1535. The bias is unchanged.
Mode 1: an always-on latent at a = s+ beside a semantic latent at s+/2 takes softmax weight 0.986 against 0.011.
Mode 4: zero entries stay zero. With one active latent, LSE = 0.3921 and max - ln(M)/tau = 0.3919, which is the "uncontrasted max" limit the theorem warns about. At a/s+ = 0.1 the zeros hold 98% of the weight.
Only modes 2 and 5 are addressed.
Curation reduces modes 1 and 3 but does not enforce m_c = 1. The dedup threshold is 0.70. The stored bank keeps SAE 10231 (foreshadow, symbolize, Symbols, symbolism, symbolizes) and SAE 11571 (symbol, symbolize, simbol, Symbol, symbolism) as two concepts. Line 611 reports a maximum co-firing Jaccard of 0.476 and 0.618 among discovered niches.
The negative bank is not "structural SAE hubs" (245). The code forbids them, and the hubs 197 and 23 named at line 455 are not in it. No stage addresses mode 4.

Fix: Limit the proposition to modes 2 and 5. Say that the frequency band and deduplication reduce modes 1 and 3, with the residual overlap reported. Say that mode 4 remains. Correct the abstract and the description of the negative bank.

What would show this finding wrong: A derivation in which the duplicate bias, the hub weight or the zero-entry count changes under a -> tanh(a/s+).

### P2-T-7. The noise in the information gain contains the naturalness penalty, and the trap gate passes only because of it

Severity high; raised earlier, still in text. Where: P2 lines 84, 182-186, 264, 764-765; code src/llm_efe_picbreeder/teacher/discrete_eot.py:265-271, src/llm_efe_picbreeder/observer/rff_blr_batch.py:153, scripts/run_phase0_sanity.py:507-560; data outputs/shared/phase0_sanity*/summary.json (gate2_trap) (all under llm_efe_picbreeder)

Claim: sigma^2_alea "is the empirical discrete EoT aleatoric variance" (182), equal to sigma_0^2 + alpha_jit V_EoT (264); Gate 2 passes with structured/trap BALD 3.76 and 4.26 (764).

Evidence: The code adds alpha_nat * max(0, -R_nat) to the noise. alpha_nat is 0.25 in every Track 2 config and 1.0 in Track 1 and the pre-flight. R_nat is the penalty on NLL, repetition, length and dark matter. The numerator uses the view-mean feature, not psi(z(o)). Neither is in the paper. The mismatch was reported on 2026-12-10.
The effect on the pre-flight gate is new. On Gemma-3-1B the mean trap noise is 1.497, of which 0.05 + 3(0.0919) = 0.326 follows line 264. The other 78% is R_nat (81% on GPT-2). Holding each category's stored epistemic variance fixed and removing that term, the ratio falls from 4.26 to about 1.8 and from 3.76 to about 1.6. Both are below the gate's 2.0. This uses category means of two items each, so it is approximate.
The view variance alone separates traps from structured text by 2.32 and 1.14.
The gate also pre-seeds the observer with four passes over stimuli from the same four trap classes, which Appendix B does not say. The gate is therefore not evidence for Theorem 4(1).
Separately, "Ledoit-Wolf" (84) is a fixed ridge at 0.1 times the median eigenvalue (stored ratio 0.1000).

Fix: Print the noise that was used, alpha_nat and alpha_jit per phase, the view-mean feature and the pre-seeding. Report Gate 2 with alpha_nat = 0. Replace "Ledoit-Wolf" with "ridge".

What would show this finding wrong: Per-item Gate 2 values with alpha_nat = 0 that keep the ratio above 2.0 on either model.

### P2-T-8. "Exact infinite memory" describes a finite feature model that Tracks 1 and 3 overfill many times

Severity medium; raised earlier, still in text. Where: P2 lines 182, 217, 691; configs/tier1_gemma3_1b_track1.yaml (rff_dim 512), scripts/run_phase1_track1_ufr.py:2006-2026 (256 on the torus), configs/phase7_shared_bridge.yaml (rff_dim 256); data outputs/paper2/phase2_observer_l8/runs (regime_diagnostics) (all under llm_efe_picbreeder); docs/rff-saturation_2026-12-20.md

Claim: psi maps to R^p with p = 1024 (182); frozen whitening gives "exact infinite memory in O(p^2) space and time, and O(1/n_c) asymptotic contraction of degenerate clusters" (217).

Evidence: p is 1,024 in Track 2A only. It is 512 in Track 1, 256 on the torus and 256 in Track 3.
The posterior takes 1,800 winners in Phase 2 (stored rff_num_observations), 3,116 in Track 1 Flat (259 x 12 + 8) and 5,320 in Track 3 (380 x 14). N/p is 1.8, 6.1 and 20.8.
On isotropic inputs with those p, N, bandwidths and noise, the ratio of variance at unseen points to variance at archived points is 1.90, 1.19 and 1.06. The exact kernel gives 11.3, 10.7 and 6.7. In the Track 3 setting the posterior can hardly tell visited from unvisited.
This is a synthetic check. Real winners repeat directions: the stored trace after Phase 2 is 605 to 629 of 1,024, so the loss there is smaller and has not been measured. In Paper 1's runs, 1,024 features kept 14% of the exact kernel's variance after generation 84 and exact copies were re-selected.
The cluster claim is also too strong. The cited Part 2 gives O(1/n_c) + 3 kappa epsilon / lambda, a floor unless the copies are identical.

Fix: Write "an exact sufficient statistic of the p-feature model". Give p and N per track. State the saturation regime, or use the exact kernel, which costs little at these N. Add the epsilon floor.

What would show this finding wrong: A replay of the stored Track 1 or Track 3 winners in which the feature posterior and the exact kernel give similar unseen/archived contrast.

### P2-T-9. The Track 1 awakening numbers do not test the proposition they are said to confirm

Severity medium; new. Where: P2 lines 84, 304-305, 364, 374, 553, 576; code src/llm_efe_picbreeder/diagnostics/ufr_suite.py:631-645, 829-834, src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:2255-2330; data outputs/paper2/phase1_track1/summary.json, outputs/paper2/phase7_shared_bridge/runs (all under llm_efe_picbreeder)

Claim: Step 1 awakens "100% of output-layer off-support weights"; Step 2 recruits the layer below, "recruiting dense FER shortcuts within L steps" (304-305). Measured 96.8%/94.9% and 99.2%/97.9% are "in line with" it (374).

Evidence: The algebra is right (eta|g|/(|g|+eps), then 0.7441 eta). The measured sets are not the proposition's sets.
Track 1 has one output. The code comment says "for d_out == 1, the output row W^(L) has 0 off-support zeros". The reported fraction pools the hidden layers.
On 8 of 10 language-model seeds the Step-1 fraction is exactly 1.000. Every hidden off-support weight already has a gradient at Step 1, so part 2's set (g1 = 0, g2 != 0) is empty.
The "Step-2" column is the share displaced by more than 0.5 lr after two steps. It falls below Step 1 (0.968 to 0.949, 0.992 to 0.979). That is not recruitment.
Track 3 does have output-layer zeros, and there the 100% clause is false. The loss covers one of eight outputs, so seven rows have zero gradient. The printed 100.0% drops zero-gradient weights first. Unfiltered it is 87.5% to 100% of the edited row (mean 95.7%) and 8.9% of all off-support weights.
No fracture metric is computed after an edit, so "FER shortcuts" is unsupported.
"Single-step" forgetting (84, 576) is 120 Adam steps (forgetting_steps_single: 120). The paper does not say so, and readers will confuse it with the proposition's Step 1. That last point was raised on 2026-12-10.

Fix: State the result as: every off-support weight with nonzero gradient moves by about eta. Report gradient support for the sets the proposition names. Remove the Track 1 row as confirmation. Replace "single-step" by "single-edit (120 Adam steps)". Delete the FER clause or measure novel maps after the edit.

What would show this finding wrong: A Track 1 port with off-support output weights, or a post-edit novel-map measurement showing fracture.

### P2-T-10. The 38 dB cutoff does not decide the language-model results, but the paper misstates the rule and does not apply it

Severity medium; raised earlier, still in text. Where: P2 lines 298, 349-363, 374, 378; code src/llm_efe_picbreeder/diagnostics/stage2_controls.py:36-57; data outputs/paper2/phase1_track1/summary.json and phase1_track1_10seed/summary.json (stage2_controls/port_parity, per_seed) (all under llm_efe_picbreeder)

Claim: Twins are trained "strictly to behavioral parity (R^2 >= 0.99 or PSNR >= 38 dB)" (298).

Evidence: The code requires both conditions. Table 2 averages all ports, including twins that fail both: SGD-twin R^2 = -0.0001 at 25.0 dB (Gemma-2-2B, seed 137) and 0.258 at 12.3 dB (torus, seed 42). Under the "or" rule 1, 2 and 2 of the 10 evolved ports still fail on the three teachers.
I swept the SGD-twin cutoff on the ten-seed run at seed level (no cutoff, 30, 34, 38, 42 dB). On Gemma-3-1B novel maps stay 3.98 to 5.79 times fewer and forgetting 2.23 to 2.66 times lower. On Gemma-2-2B the ranges are 4.71 to 5.04 and 2.94 to 4.29. Every retained seed agrees in sign at every cutoff. The cutoff mainly costs seeds: 10, 8, 8, 7, 6 and 10, 9, 8, 7, 6.
The torus is different. Its 9.00 forgetting ratio (4/5) rests on the 12.3 dB twin. Without that seed it is 2.22 (3/4, p = 0.5). At ten seeds it is 7.43 (7/10) with no cutoff and 1.67 (3/6, p = 0.78) at 38 dB.
The novel-map result holds at every cutoff on all three teachers.

Fix: Write "and". Print the sweep instead of defending one number. If one number is wanted, tie it to the effect: a fit error below 10% of the forgetting difference needs about 32 dB on Gemma-3-1B and 34 dB on Gemma-2-2B. Withdraw the torus 9.00 ratio.

What would show this finding wrong: Per-port metrics showing that the sign flips on a retained language-model seed at some cutoff between 0 and 42 dB.

### P2-T-11. Theorem 1 bounds a quantity the selector discards, and the arm it condemns explores most

Severity medium; new. Where: P2 lines 95, 187-191, 196-203, 425; code scripts/run_phase2_observer_ablation.py:884-902; data outputs/paper2/phase2_observer_l8/runs/raw_unwhitened_rff_seed*.json (all under llm_efe_picbreeder)

Claim: The first of "four mathematical obstacles" is that raw kernels "undergo spectral collapse and premature false familiarity" (95); part 3 says this is "causing BALD to chase rogue norm" (201).

Evidence: Parts 1 and 2 are correct in the kernel limit. Part 2 is an upper bound on the level of the epistemic variance. Eq. outer_score uses the within-generation z-score of I, which removes the level. Only the ordering of candidates matters, and no part of the theorem bounds the ordering.
The stored runs show it. The raw arm meets the hypotheses: its selected winners have mean pairwise cosine 0.996, so epsilon is about 0.004 against l_min^2 = 0.172, and the raw Gram effective rank is 1.27. It still has the most valid niches (59.2 against 40.0) and higher archive effective rank and Vendi score on 5/5 seeds.
The raw arm also ran with the bandwidths calibrated in whitened space (0.415, 0.851, 1.452). That handicap is not stated.
The theorem is a condition on cap diameter against bandwidth. It is not a property of anisotropy, and recalibrated bandwidths would remove it.
Part 3 proves only an orthogonal split of the distance. The causal clause has no argument.

Fix: State the theorem as a bandwidth condition. Say that it concerns the level of the score, which standardization removes. Drop the causal clause of part 3. Add a raw arm with bandwidths calibrated on raw distances. Stop calling this an obstacle to search.

What would show this finding wrong: A bound on the ranking of candidates under the raw kernel, or runs in which a raw arm with matched bandwidths loses breadth.

### P2-T-12. The numerical ledger cannot be rerun, and three of its rows do not test the statement they name

Severity medium; new. Where: P2 lines 241, 712, 717, 728, 730, 733; plan vault: docs/research/2026-12-06-llm-latent-picbreeder/04_math_theory_and_ufr_metrics.md lines 5, 233, 505-518

Claim: "our executable float64 verification suite confirming every analytical prediction to machine precision" (712); "5/5 test suites passed" (717).

Evidence: The plan names the suite as scratch/verify_math_theorems.py. No such file exists in the repository or the vault, or in either git history.
Row 2a (Theorem 1): the plan gives the synthetic raw data a mean cosine of 0.6805. Then epsilon is about 0.32, twice l_min^2 = 0.16, and kappa*epsilon = 0.89. That is outside the theorem's hypothesis epsilon << l_min^2. The raw effective rank of 6.54 is not a collapse to 1.
Row 3a (Proposition 2): the maximum of 2.7698 is the exact kernel's. The p = 1,024 map defined at line 182 exceeds the bound (next finding).
Row 5 (Proposition 3): one scenario, for a clause that is false (last finding).
Machine precision applies to rows 1b, 1d, 3b, 4 and the Loewner part of 2a.
Line 241 says rare features are inflated "by orders of magnitude above strong semantic concepts". The ledger's own ratio is 139.48/24.76 = 5.6.
The arithmetic I could recompute is right: ln(50)/20, 139.48 and 24.76 with CV = 0.35, kappa = 2.774235, and 0.0243.

Fix: Commit the script or remove the table. Redo row 2a at epsilon << l_min^2 and row 3a with the implemented map. Replace line 712 by a list of what each row checks.

What would show this finding wrong: The script in either repository producing the printed values.

### P2-T-13. Proposition 2 and Theorem 4(1) omit the hypotheses that make them true

Severity low; raised earlier, still in text. Where: P2 lines 139, 182, 264, 272, 279; plan 04_math_theory_and_ufr_metrics.md section 2.4; code src/efe_picbreeder/observer/rff_blr.py, llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/discrete_eot.py:35-38

Claim: V_EoT^psi = (1/V^2) sum (1 - k) <= min(1, kappa V_EoT^z) (272); I(o_adv)/I(o_inv) <= ... < 1 (279).

Evidence: The plan states both hypotheses: "in the multi-scale GP limit" and "At equal epistemic variance". The paper dropped them.
Proposition 2: with psi as defined at line 182 (p = 1,024 random features), the middle equality and the bound fail. For stored bandwidths (kappa = 2.555, d' = 128) and view distance 0.05, 47.5% of random pairs exceed kappa V^z. The largest ratio is 3.37. The worst tangent direction reaches 6.82, or 2.67 times kappa. The exact kernel stays at 2.549. Only the first identity and the lower bound hold for a finite map.
Theorem 4(1): take a brittle artifact that is new (epistemic variance 1, V_EoT = 0.5) and an invariant one already visited 20 times (sigma_0^2 = 0.05, alpha_jit = 1). The ratio is 0.518/0.0243 = 21, not below 1. The statement also needs V_EoT(o_inv) = 0.
Line 139 says T_1 is the identity. In Track 2A both views are instruction prefixes.
No result in the paper uses the bound of Proposition 2.

Fix: Add "in the kernel limit" to Proposition 2 and to Theorem 1(2). Add "at equal epistemic variance, with V_EoT(o_inv) = 0" to Theorem 4(1). Correct T_1 for Track 2.

What would show this finding wrong: A finite-p proof of the bound, or a sentence in the statement that fixes a common epistemic variance.

### P2-T-14. Proposition 3(iii) is false for the implemented rule, and part (ii) has no content in Track 2A

Severity low; new. Where: P2 lines 291, 707, 733; code llm_efe_picbreeder/src/llm_efe_picbreeder/engine/branching_archive.py:297-324

Claim: "near-identical clones (cos >= 0.9995) occupy at most 1 of K_niche slots" (291).

Evidence: The in-place branch replaces only the nearest duplicate. A candidate close to two archived elites then sits next to the other one.
Counterexample run with the repository's SymmetricConceptArchive at its run settings. Points lie on one great circle. Insert (angle, detail): (0 deg, 0.50), (6 deg, 0.90), (2.9 deg, 0.60), (4.4 deg, 0.70). The bucket ends with the entries at 6 and 4.4 degrees. Their cosine is 0.99961, so two clones hold two of three slots. A fifth insert at 5.15 deg with 0.80 gives 0.99989.
The weaker invariant, no two entries with cosine at or above 0.995, fails more easily.
In simulated lineages the clone clause failed in 0 to 1.6% of runs and the 0.995 invariant in 0 to 81%, depending on dimension and step size. The effect on the reported archives is probably small. I could not check, because embeddings are not stored.
Parts (i) and (ii) held in 16,000 random insertions. In Track 2A part (ii) says nothing, because detail and margin are the same number there.

Fix: Remove every bucket member within the threshold of an admitted candidate, or restate (iii) as: a candidate never adds a slot when it has a duplicate in the bucket. Drop part (ii) for Track 2A.

What would show this finding wrong: A run of the four inserts above that leaves one entry in the bucket.

### P2-T. Checked and found correct

- Theorem 1 part 1: lambda_1(K) >= n(1 - kappa eps), the entropy bound and erank -> 1 as eps -> 0 are correct. The entropy step needs kappa eps <= 1 - 1/n.
- Theorem 1 part 2: the constant 3 kappa eps / lambda is right in the kernel limit (kappa eps from the cross term plus 2 kappa eps from the residual, with c0 = n0/(n0 + lambda sigma_max^2)).
- Theorem 2 Part A: Loewner monotonicity, monotone BALD for a fixed artifact with fixed noise, and the Woodbury cost are correct. The code's covariance times precision matches the identity to 3e-15.
- Theorem 2 Part B(i) as an existence result: for copies of one winner the increase holds for every n >= 1 in the kernel limit. The printed value 0.0243 is reproduced.
- Theorem 3 parts 1, 2, 3 and 5: the bound, the gauge map, the log(m_c)/tau limit, the variance formula and the z-score at the active mean are correct. w_sem < 1e-80 at tau = 20, Delta s = 10 holds for the stated dictionary widths.
- Proposition 1 parts (i) to (iii), without the last clause, are correct.
- Proposition 2: the prior-variance identity E_w[Var_T(w^T psi)] = V/lambda holds for any feature map. kappa = 2.774235 for lengthscales 0.4, 0.8, 1.4 is right. The bound holds for the exact kernel.
- Theorem 4 part 2: the population SD, the threshold (V-1)^(-1/2), the min(u1,u2) identity at V = 2 and the correction=1 formula are correct. compute_u_eot_sd uses correction=0 and defaults to that threshold.
- Proposition 3 parts (i) and (ii) hold for the implemented archive in 16,000 random insertions. The proof wrongly applies the 5e-4 deadband to all in-place updates, but the conclusion is unaffected.
- Proposition 4: the first Adam step eta|g|/(|g|+eps), the second step eta sqrt(1+beta2)/(1+beta1) = 0.7441 eta, and the SGD orders are correct for |g| much larger than eps.
- Sequential parent selection in rff_blr_batch.py: the sum of stepwise gains equals half the log-determinant of the selected batch to ten decimals, so "exact rank-1 sequential BatchBALD" is right as algebra.
- Whitening code: the projection is frozen after fit, and the stored ridge is 0.1000 times the median retained eigenvalue.
- Table 2 values 3.23, 5.38, 2.29 and 3.82 reproduce from per_seed with no parity filter.
- Phase 2 table: revisit rates, niches, effective rank, Vendi and winner KoLeo reproduce from phase2_observer_l8.
- P1 now states that the regression target is never observed, that contraction does not preclude cycles, that Proposition 2 is a kernel-limit result, and that the selector does not minimize G. Only its title contradicts this.

### P2-T. Not checked

- Saturation of the calibrated activation in Phases 3B and 5B. Those runs do not store s_c, only u_detail, so the decomposition rests on Phase 3 (fixed templates).
- Loss of novelty at unseen points in P2's live runs. Winner embeddings are not stored, so I have only the covariance trace and a synthetic isotropic check.
- Whether any reported archive holds two entries with cosine >= 0.9995. Embeddings are not stored.
- Whether every Track 1 port has an empty output off-support set. Genomes are not stored; this rests on the code comment and the layerization rule. A dead-end hidden node in the last hidden layer would be an exception.
- Gate 2 per item without the R_nat term. I used category means of two items.
- Whether novelty, connection cost or the concept curriculum causes the Track 3 differences. No ablation exists.
- Whether online whitening with a recomputed posterior would match or beat the frozen arm. No such run exists.
- Primary sources for BALD, expected free energy and Ledoit-Wolf shrinkage were not opened. The findings rest on algebra, code and stored data.
- The propositions of P1 were not redone, as instructed. The theorems of P3, P4 and M34 were outside my scope.
- Seen in passing, outside my scope: the wall times at P2 lines 401 and 423 (265.88 min, 986.5 s, 602.0 s) match phase2_observer. The other columns come from phase2_observer_l8, which stores 184.1 min, 690.2 s and 412.7 s.
- Seen in passing, outside my scope: PUBLICATION_ROADMAP.md item 2.2 reports a cause for the 0.112 unrelated drift, while P2 line 524 says the cause is undetermined. I did not verify the diagnosis.

## P3-E. Paper 3 and the fixed-span half of the merged draft, evidence

The printed tables are accurate: every cell I recomputed in the eight result and statistics tables matches the stored files. The one positive result left, that the sparse graft forgets 20 to 35 times less than dense adapters and 736 to 2,900 times less than LoReFT and LoRA, does not mean what the text says. The graft scores low because it switches itself off: after six tasks it keeps 7% (Gemma-3) and 36% (Gemma-2) of the only skill it had, and on two of five seeds per model it is exactly the identity map. Two comparators are misdescribed: the "soft prompt" is a residual-stream MLP, and static steering is given the true skill label of each test prompt. The refutations of P3-H1, H2, H4 and H5 stand on both models, but the refutation of P3-H3 on Gemma-3 rests on scoring 0/0 as 1. The work can be published as a negative result once these claims and descriptions are corrected.

Recommendation: major revision.

### P3-E-1. The sparse graft forgets little because it loses its first skill and then does nothing

Severity critical; new. Where: P3 lines 84, 99, 542, 545, 553, 588, 807, 824; M34 lines 88, 648, 651, 923. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b and p3_suite_b_gemma2_2b, runs/seed_*.json, suite_b2.arms.<arm>, lift_matrix and kl_matrix (Gemma-3), matrices.lift and matrices.forgetting_kl (Gemma-2)

Claim: "preserves general language modeling, Integrity-32 accuracy, and prior skills across six tasks" (P3 553); "cuts forgetting KL 20.5x-35.2x below dense SAE-span adapters and 736x-2,900x below LoReFT, LoRA, and cumulative O-LoRA" (P3 84)

Evidence: The metric is the KL between the adapter when a task was finished and the adapter later. An adapter that does little and then switches off scores well on it.

T0 (the eight Suite A skills) is the only thing the graft had learned. T0 test lift under Adam, five-seed mean, at the start, after T1 and after T6: Gemma-3 +0.0427, +0.0046, +0.0028 (7% kept); Gemma-2 +0.0100, +0.0005, +0.0036 (36% kept). Gemma-3 per seed, start to end: 0.0381 to 0, 0.0555 to 0.0104, 0.0433 to 0.0030, 0.0325 to 0, 0.0439 to 0.0007. Dense UFR+X starts from the same function and ends at +0.0265 and +0.0134. The sparse graft loses more T0 lift than dense UFR+X on 5/5 and 4/5 seeds.

At T6 the graft's lift is exactly 0.0 on all seven test sets for seeds 42 and 512 (Gemma-3) and 137 and 1024 (Gemma-2). Its lift on the task just trained is exactly zero in 17 of 30 cases (Gemma-3) and 14 of 30 (Gemma-2). P3 545 mentions exact zeros only as a problem for KL denominators.

The six-task mean hides the loss. On Gemma-3 seed 42 it is (0.002171+0.000033+0+0+0+0)/6 = 0.000367, with T0 erased completely. On T0 alone the dense arms' KL is 3.5 to 4.0 times the graft's (Gemma-3) and 4.0 to 5.4 times (Gemma-2), not 20 to 35.

Per nat of current-task lift the order reverses on Gemma-3: graft 0.257, dense arms 0.120 to 0.139, CAST 0.024. On Gemma-2 it is 0.033, 0.068 to 0.099 and 0.014. The pipeline's own report (P3_SUITE_B_GEMMA3_REPORT.md line 70) says such arms "have a tiny numerator AND denominator, so compare per-nat values only at matched lift". The papers omit this. CAST keeps 101% and 133% of its T0 lift. The 77.5% off-topic exact match is the mean of 1.0, 0.625, 0.5, 1.0, 0.75, and the two 1.0 values are the null grafts.

Limits: the dense arms also lose the T0 lift right after T1 (Gemma-3 -0.0002, +0.0100, -0.0040) and regain part of it later, so no gradient-trained arm on this span retains T0. The 2026-12-09 review (M1, M2) raised the near-null edit and the unmatched lifts. The loss of T0 and the identity maps are new.

Fix: Report the lift kept on each earlier task next to forgetting KL, count the null seeds, and put CAST in the same comparison. Remove the forgetting ratios and the phrase "prior skills" from the abstract, discussion and conclusion, or say that the graft forgets little because it switches off.

What would show this finding wrong: Runs in which the graft's T0 lift after T6 is at least half its starting value on most seeds while the T0-only KL ratio to the dense arms stays above 10.

### P3-E-2. No soft prompt was run; the control is a two-layer residual-stream MLP

Severity critical; new. Where: P3 lines 84, 99, 177, 318, 342, 356, 371, 373, 553, 566, 588, 712-713, 724-725; M34 lines 96, 192, 424, 448, 462, 476-479, 908, 961, 1209-1210, 1221-1222. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/baselines_graft.py lines 977-1052; p3_suite_a_protocol.py line 1957 at the run commit 88f29cc. Checkpoints: outputs/paper3/p3_suite_a_*/checkpoints/seed_42.pt, key unconstrained_soft_prompt

Claim: "Unconstrained Soft Prompt & Input prefix embeddings" (P3 177); "198x-241x lower KL than soft prompts, but soft prompts exceed its fluency-gated lift on every seed" (P3 84)

Evidence: The run builds this arm with whitening=w_hook, which selects mode "unconstrained_mlp". Each token's hook-layer residual is whitened to 16 coordinates and passed through a 32-unit tanh layer, and the d_model-sized output is added to that residual. Nothing is prepended to the input.

The printed parameter counts confirm it: 16*32+32+32*1152+1152 = 38,560 and 16*32+32+32*2304+2304 = 76,576 (P3 342, 356). The Gemma-3 checkpoint holds w_white (16, 1152), fc1.weight (32, 16) and fc2.weight (1152, 32).

The arm is trained on cross-entropy alone, while LoReFT has an off-topic KL term and the dense MLPs a dormancy hinge. The 198x and 241x ratios therefore compare a penalized arm with an unpenalized one. Neither paper describes the network or its loss.

The registered control reads "Unconstrained Soft-Prompt / Unbounded Residual", so the P3-H1 refutation survives as a result about an unbounded residual MLP. Nothing in the data says how a soft prompt would do.

Fix: Rename the arm in both papers, correct its row in the method table, and state its architecture and loss. Or run a real soft prompt.

What would show this finding wrong: A registered Suite A run whose control prepends trained embeddings to the input sequence.

### P3-E-3. In Suite B1 the sparse graft also loses the untouched skills, and it does not learn the edit

Severity high; new. Where: P3 lines 84, 99, 430, 432, 553, Table suite_b1, Figure suite_b_frontier panel A; M34 lines 536, 538. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b/runs/b1_seed_*.json, suite_b1.dormancy_cells.margin_per_channel__ste_selective.cells (untouched_pre_lift, untouched_post_lift, target_test_ce_drop); p3_suite_b_gemma2_2b/runs/b1_seed_*.json, suite_b1.matrix.compatible (untouched_lift_t0, untouched_lift_after, probe_ce_drop)

Claim: "sparse-DAG UFR forgets 1.43x-1.96x less than dense UFR+X on compatible edits" (P3 99)

Evidence: Lift on the untouched skills before and after the compatible Adam edit, sparse DAG: 0.0436 to 0.0027 (Gemma-3, 6% kept) and 0.0106 to 0.0002 (Gemma-2, 2% kept). Dense UFR+X keeps 6% and -47%, the random mask 3% and 0%, the dense MLP 26% and 2%.

After the edit the sparse graft's KL to the base on those prompts is 0.00040 on Gemma-3, against 0.00026 for no adapter at all, which is rounding. So 0.0021 nats of forgetting is about what it costs to delete the graft. Only the dense MLP under SGD keeps the skills (94% and 74%).

The sparse graft does not learn the edit. Its drop in target cross-entropy is +0.0020 [-0.0061, +0.0101] on Gemma-3 (test) and +0.0047 [-0.0054, +0.0149] on Gemma-2 (probe). Dense UFR+X reaches +0.0748 [+0.0333, +0.1164] and +0.0545 [+0.0031, +0.1060]. The registered P3-H4 asks for the comparison "at matched target CE drop". The papers do not say that this condition was not met.

Panel A of the figure starts its y axis at 5e-4 (run_p3_suite_b_gemma3.py line 3559). The dense MLP compatible-SGD bar (0.00023), the lowest of the 16, is therefore not visible. P3 432 gives that number but not that this arm alone keeps the skills.

Fix: Print the lift kept on untouched skills and the target CE drop beside forgetting KL, state that the matched-CE condition failed, and extend the axis so that all 16 bars show.

What would show this finding wrong: Untouched-skill lift after the edit above half its starting value for the sparse DAG, or a sparse-DAG CE drop comparable to that of dense UFR+X.

### P3-E-4. Suite B2 arms do not start from parity and were not tuned alike

Severity high; raised earlier, still in text. Where: P3 lines 438, 443, 476; M34 lines 544, 549, 582. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b and p3_suite_b_gemma2_2b, runs/seed_*.json, first entry of each lift matrix, and selected_mult per task

Claim: "all 14 arms start from matched Suite A 8-skill base parity" (P3 438); "all 14 arms from matched T0 parity" (P3 443, 476)

Evidence: T0 test lift before any continual task, Gemma-3 / Gemma-2: sparse graft and dense UFR+X +0.043 / +0.010; dense MLP 1.2k +0.070 / +0.024; LoReFT r=4 +1.234 / +1.364; LoRA and O-LoRA -0.678 / -1.065.

LoRA and O-LoRA start worse than the unedited model on every seed. Their 120-step pre-adaptation drives training cross-entropy from about 6.2 to 0.66-1.13 (Gemma-3) and 0.03-0.08 (Gemma-2). Their later T0 change then counts as forgetting although it is an improvement: LoRA's T0 lift goes from -0.68 to +0.41 on Gemma-3. T0 supplies 41% of LoRA's six-task forgetting sum on Gemma-3 and 42% on Gemma-2. Part of the ratios against LoRA and O-LoRA is therefore the repair of a bad start.

Tuning: the two dense MLPs chose the top learning-rate multiple, 3x (0.015), in 51 of 60 seed-task fits on Gemma-3 and 44 of 60 on Gemma-2, by validation lift alone. The sparse graft, dense UFR+X, random mask and direct NEAT stayed at 0.005. A higher rate raises both lift and forgetting. It inflates the 20.5x to 29.9x ratios against the MLPs in the graft's favor, and it puts the graft at a disadvantage on plasticity. The dense UFR+X ratios (21.1x, 35.2x) are at equal rate.

The 2026-12-10 review asked for T0 lift per arm (M3, open) and for tuned comparators (N3).

Fix: Print T0 lift per arm and delete "matched T0 parity". Tune every arm on the same grid, or compare at equal rate. Stop the LoRA pre-adaptation on validation, or leave T0 out of its forgetting mean.

What would show this finding wrong: Equal T0 lifts in the stored lift matrices, or a selected multiple of 1 for the dense MLPs.

### P3-E-5. On Gemma-3 the P3-H3 refutation comes from counting 0/0 as 1.0 on three seeds

Severity high; raised earlier, still in text. Where: P3 lines 84, 312, 381, 572; M34 lines 403, 487, 910. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b and p3_suite_a_gemma2_2b, summary.json hypotheses.P3-H3 and runs/seed_*.json arms.<arm>.paraphrase_gap_evo0_vs_para. Code: p3_suite_a_protocol.py paraphrase_gap_ratio (line 3369 at 88f29cc, 3541 now) and score_p3_h3 (line 3553 now)

Claim: "a no-EoT ablation stays within 1.5x of its paraphrase gap on 4/5 seeds" (P3 84); "None of the five verdicts depends on these values" (P3 312)

Evidence: The scored gap is max(0, lift on the first evolution split minus lift on paraphrases). The scorer returns 1.0 when both gaps are zero.

Stored gaps, graft then no-EoT. Gemma-3: seed 42 0 and 0.00145; seed 137 0 and 0; seed 256 0 and 0; seed 512 0.00374 and 0; seed 1024 0 and 0. Gemma-2: seed 42 0.00268 and 0; seed 137 0 and 0; seed 256 0 and 0.00400; seed 512 0.01165 and 0; seed 1024 0.00029 and 0.00023.

On Gemma-3 three of the four seeds counted as within 1.5x are 0/0. If 0/0 is undefined, one seed of five remains and the kill does not fire. The scorer's rule then gives PARTIAL, because the other two H3 kills did not fire (checks: kill_bald_sep_lt_5x_majority false, kill_direct_matches_q_reach_and_utility_3of5 false). On Gemma-2 three seeds remain and the kill stands. Only one of the ten pairs compares two positive gaps.

P3 312 lists the paraphrase-gap comparison among the values affected by a data confound and says no verdict depends on them. For P3-H3 that is false on both models, since the gap kill is the only kill that fired. Neither paper defines the gap or the tie rule. P3 381 then quotes a different gap (standard minus paraphrase, 2.42x).

The tie rule can be defended, since zero is within 1.5x of zero. The result then reads "there was no gap to cut", not "EoT does not help". The 2026-12-10 review (its lines 853 and 897) asked for the tie convention to be stated. The effect on the Gemma-3 verdict is new.

Fix: Define the gap and the tie rule. Say that the scored gap was zero for the graft on 4/5 Gemma-3 seeds, so EoT was not tested there. Report the Gemma-3 verdict as depending on that convention, and correct line 312.

What would show this finding wrong: Positive gaps for both arms on most seeds, or another P3-H3 kill that fired.

### P3-E-6. The plasticity score largely measures learning of shared sentence templates

Severity high; raised earlier, still in text. Where: P3 lines 84, 309, 438, 547, 578; M34 lines 400, 653. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b and p3_suite_b_gemma2_2b, summary.json zero_leakage.beyond_hashes.suite_b2. Code: src/llm_efe_picbreeder/grafting/benchmark_suites.py lines 1031-1061 and 1521-1670, tail_runner.py lines 398-470

Claim: "All prompt splits enforce zero SHA-256 substring overlap" (P3 309); "38.0%-44.4% for unrestricted PEFT" (P3 84)

Evidence: The check hashes whole normalized prompts and continuations, not substrings. I rebuilt the stream from the repository code. Each of the six tasks uses two opening sentence frames, the same two in train, validation and test. Only the noun phrase and the continuation differ. Every T3 target begins "Therefore, by" in train and test.

The stored audit says the same, and neither paper reports it. Share of test continuations whose first word also occurs in training, T1 to T6: 0.50, 1.00, 1.00, 1.00, 0.875, 0.25. First two words: 1.00 for T3. Every coined entity in the T2 and T4 tests also occurs in training. Each 32-item test has 16 distinct continuations.

Accuracy covers only the first four continuation tokens, which the papers do not state. On T3 the base scores 0.281 / 0.289 (Gemma-3 / Gemma-2), LoReFT r=4 0.773 / 0.792, LoRA 0.741 / 0.777 and O-LoRA 0.742 / 0.769, close to the 3/4 a fixed opening would give. T3 alone supplies 42% of LoReFT r=4's mean gain over base on both models, and T1 and T3 together 64%.

Without T3 the P3-H5 kill still fires: 0.212 against 0.349 (61%) and 0.228 against 0.365 (62%). The 2026-12-15 audit raised the T3 opening (item P3-28); the papers do not mention it.

Fix: Say "no whole prompt or continuation is repeated", report the stored template audit, state the four-token scoring, and score T3 beyond the fixed opening or use unseen frames in the test split.

What would show this finding wrong: T3 gains of similar size once the shared opening is excluded from scoring.

### P3-E-7. Static steering is told the correct skill of every test prompt, and neither paper says so

Severity medium; new. Where: P3 lines 84, 99, 318, 376, 553, 569, 588; M34 lines 88, 482, 923. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py, _apply_arm_on_batch (line 2136 at 88f29cc) and evaluate_static_strength_point (line 2573 at 88f29cc)

Claim: "static steering at matched lift costs only 0.8x-6.0x more off-topic KL" (P3 99)

Evidence: For on-topic prompts the code selects the steering vector by the prompt's true skill. Its comment reads "Oracle per-prompt static skill steering (strongest fair upper bound for static CAA/SAE!)". On dual-skill prompts it adds both true vectors. Off-topic KL is averaged over the eight vectors. The graft and CAST get no label. The word "oracle" appears in neither manuscript.

This helps static steering, so it lowers the ratio, against the graft. No label-free static arm was run, so the size is not measured.

A rough estimate follows. Assume lift linear and KL quadratic in the edit, each skill's lift gradient along its own vector, and no rounding. An equal blend of the eight vectors with mean cosine c to each of them then needs 1/c^2 times more KL at equal lift.
- CAA (static_caa.directions in the checkpoints): c = 0.87 and 0.71, factors 1.3 and 2.0, because these vectors overlap strongly (mean pairwise |cosine| 0.71 and 0.43).
- SAE atoms (atom_bank.decoder_atoms in p3_phase0_sanity/*_artifacts.pt): c = 0.41 and 0.37, factors 6.0 and 7.3.

The CAA ratios would then lie between 1.5x and 4.2x, still under the 5x kill bar, so P3-H2 would stay refuted. The SAE-clamping ratios would rise to 5.7x to 36x, so that half of the evidence probably depends on the label.

Fix: State in the abstract and methods that static arms receive the true label, and add one label-free static arm (an equal blend, or one vector chosen without the label).

What would show this finding wrong: Evaluation code that applies a label-free static vector on the A-Test prompts.

### P3-E-8. A dense MLP on the same span beats the sparse graft on lift and collateral together; the text reports only the lift

Severity medium; new. Where: P3 lines 84, 99, 376, 379, 553, 588 and Table suite_a; M34 lines 88, 482. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b and p3_suite_a_gemma2_2b, runs/seed_*.json, arms.<arm>.a_test_lift and a_off_wiki_kl

Claim: "dense MLPs on the same span reach higher test lift" (P3 84), with no word on their collateral

Evidence: Gemma-3, 1.2k MLP against the graft: lift higher on 5/5 seeds (0.0695 against 0.0427) and WikiText KL lower on 5/5 (0.00108 against 0.00134). The 9.2k MLP has higher lift on 5/5 and lower KL on 4/5. On Gemma-2 the 1.2k MLP wins on both axes on 2/5 seeds and the 9.2k MLP on 1/5.

Over two models, five seeds and two MLP sizes, the MLP wins on both axes in 12 of 20 cases and the graft in none. The 1.2k MLP's anti-steering rate is also lower (0.202 against 0.233, and 0.352 against 0.466).

The low collateral therefore comes from the span, the cap and the hinge, which the MLPs share, and not from the evolved DAG.

Limits: these KL values are near the bf16 rounding floor, so the KL half is weaker than the lift half. In the one float32 pilot (Gemma-2 seed 42) the 9.2k MLP has KL 2.0e-5 at lift 0.0157, the 1.2k MLP 1.7e-4 at 0.0204, and the graft 3.7e-5 at 0.0099. The 2026-12-09 review noted the lift gap on Gemma-2 only.

Fix: Add the joint result to the P3-H2 and P3-H3 paragraphs and to the conclusion, and repeat it in float32.

What would show this finding wrong: Per-seed values in which the graft has lower KL at equal or higher lift than the MLPs.

### P3-E-9. The merged paper's statement that the two series use different splits is false

Severity medium; new. Where: M34 lines 391, 414, 923 (against its own line 400 and P3 309). Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/stress_tasks_p4.py lines 1287-1297 and grafting/benchmark_suites.py line 1462

Claim: "the fixed-span series evaluates on the splits of its own protocol, while the task-adaptive series enforces zero prompt and continuation overlap between train and test, which lowers every method's accuracy" (M34 391)

Evidence: build_suite_c1_stream calls build_suite_b2_stream, and the module header says "Exact Paper 3 Suite B2 6-task stream". I rebuilt both streams from the code. All six tasks have identical train, validation and test items, and neither stream shares a whole prompt or continuation between train and test. benchmark_suites.py is byte-identical at 03d568b (2026-12-08, when the disjoint pairs entered), at the two Suite B2 run commits (f6a0756, 2e2b683) and now.

"Lowers every method's accuracy" also fails. Current-task top-1 from Suite B2 to C1 on Gemma-3: graft 0.223 to 0.224, LoRA 0.380 to 0.385. The drops that occur (LoReFT r=4 0.420 to 0.386 and 0.436 to 0.410, O-LoRA 0.396 to 0.388 and 0.415 to 0.405, Gemma-2 LoRA 0.410 to 0.400) go with 35 and 24 steps per task in place of 50, and with fixed in place of tuned learning rates.

Line 923 speaks of "the ceiling that the disjoint splits impose on every method". LoReFT exceeds that ceiling on the same splits in Suite B2 (0.420 on Gemma-3, up to 0.444 on Gemma-2). Line 414 speaks of unseen entity/stem-continuation pairs. The pairs are new, but every coined entity in the T2 and T4 tests also occurs in training.

Fix: Say that both series share one split and differ in steps per task and in tuning, and drop the split as the reason for the accuracy ceiling.

What would show this finding wrong: Different item lists for Suite B2 and Suite C1 at the commits that produced the runs.

### P3-E-10. The "matched-sparsity" mask is not matched, and the stated reason for its poor fit is wrong

Severity medium; raised earlier, still in text. Where: P3 lines 84, 99, 312, 387, 432, 542, 585; M34 lines 88, 403, 493, 538, 648, 925. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/baselines_graft.py lines 847-914 and 917-969. Data: outputs/paper3/p3_suite_b_*/runs/b1_seed_*.json active_params; outputs/paper3/p3_suite_b_gemma2_2b_v5_b1

Claim: "a matched-sparsity random mask forgets no more than the evolved DAG" (P3 84); the T0 distillation data "were truncated ... that control is therefore not behavior-matched at T0" (P3 312)

Evidence: Trainable parameters per seed, graft then mask. Gemma-3: 65/123, 64/116, 61/109, 67/125, 87/189. Gemma-2: 72/222, 71/125, 97/217, 86/240, 73/171. The mask has 1.9 and 2.4 times as many. P3 387 prints the means (132.4 and 195.0 against 68.8 and 79.8) and still calls it matched.

Line 942 of the constructor copies the edge count of the layerized graft: edges = [int(m.sum().item()) for m in reference_layerized.support_masks]. That count includes the pass-through carrier edges that layering adds (30.8 of 70.4 on Gemma-3, 57.4 of 107.6 on Gemma-2). The mask makes each of them a trainable weight and gives every neuron a bias. The graft trains only its evolved edges and biases. As a share of the dense port the densities are 7.0% against 13.5%, and 5.7% against 13.8%.

P3 312 blames truncated data for the poor T0 fit. The Gemma-2 reruns with corrected data give R2 of 0.738, 0.840, 0.768, 0.667, 0.451, against 0.741, 0.840, 0.786, 0.665, 0.454 before. The fit did not change, so truncation was not the cause.

The 2026-12-10 review raised the parameter mismatch (M11) and the different construction (N6). The carrier count and the R2 comparison are new.

Fix: Rewire only the evolved edges, keep carriers fixed at one, and match the trainable count. Call the present arm a denser random mask, and correct line 312.

What would show this finding wrong: Equal trainable counts for the two arms, or R2 near 1 with the corrected data.

### P3-E-11. The float32 results change printed values and remove the support for the lower end of "0.8x to 6.0x"

Severity medium; follows from an established item. Where: P3 lines 84, 99, 376, 430, 432, 553, 575, Tables suite_a and suite_b1; M34 lines 88, 482, 536, 538. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma2_2b_v5_b1, p3_suite_b_gemma2_2b_pilot_fp32, p3_suite_a_gemma2_2b_pilot_v5; note docs/bf16-floor-suite-b-p4_2026-12-20.md

Claim: "the compatible sparse-versus-dense UFR+X ratio stays below 2x on both models" (P3 432); "static steering at matched lift costs only 0.8x-6.0x more off-topic KL per seed" (P3 84)

Evidence: Suite B1, Gemma-2, five seeds in float32 with the corrected mask: the ratio of dense UFR+X to sparse DAG goes from 1.96 to 2.07 in the mean (per seed 1.03, 3.02, 2.04, 1.56, 3.10). "Below 2x on both models" and the range 1.43x to 1.96x no longer hold for the mean. Three seeds reach 2 and the bar asks for four, so the kill still fires. The sparse DAG beats the mask on 1/5 seeds, not 0/5. The printed WikiText KL column is mostly rounding: the sparse DAG falls from 2.8e-5 to 2.2e-6 and the mask from 5.4e-6 to 5.5e-9.

Suite A, Gemma-2 seed 42 in float32: the graft's WikiText KL falls from 4.8e-4 to 3.7e-5. The unmatched ratios change accordingly: static CAA 15.6 to 173, SAE clamping 11.8 to 125, LoReFT r=4 103 to 1,305, the "soft prompt" 237 to 3,088, CAST 1.8 to 9.1, dense MLP 9.2k 0.96 to 0.54. The matched-lift ratios on that seed go from 1.60 and 1.63 to 1.40 and 2.48.

The 0.8 end is Gemma-2 seed 512: static KL 0.00079 and 0.00080 against the graft's 0.00103. All ten Gemma-2 matched-lift values lie between 0.0006 and 0.0009, at the bf16 floor, so the Gemma-2 range 0.76 to 2.09 compares rounding. The Gemma-3 range (1.29 to 6.05) has not been redone in float32.

The P3-H2 refutation probably stands, since the pilot seed is far below 5x. The manuscripts were last edited on 2026-12-17 and 18, before the rerun.

Fix: Replace the Gemma-2 Suite B1 columns with the float32 rerun, rerun Suite A in float32 on both models, and until then withhold the Gemma-2 matched-lift range and the unmatched KL ratios.

What would show this finding wrong: Float32 runs of the remaining Suite A seeds that reproduce the bf16 ratios.

### P3-E-12. Most of the evolution runs on an objective the paper does not describe, and no control shows that the loop helps

Severity medium; new. Where: P3 lines 84, 246-264, 381, 640; M34 lines 487, 1137. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py at the run commit 88f29cc, lines 1039-1049, 1177, 1392-1447, 1587. Data: outputs/paper3/p3_suite_a_*/runs/seed_*.json evolution_history.ufr_efe_graft

Claim: "evolved via Active Inference" (P3 84), with utility L_on - lambda_KL C_KL - P_nat - lambda_conn |E| (Eq. ugraft) and "60 outer by 16 inner generations" (P3 381)

Evidence: Each outer generation makes 16 reproduction steps. Fifteen are scored by a surrogate (score_inner_population_causal): lift estimate + 0.35 x activation of the prompt's labeled channel + 0.12 x separation - 0.30 x activation of the other channels. The last one breeds from four parents that the EFE score picks out of six live candidates.

The live utility also differs from the printed equation. It adds 0.28 x labeled-channel activation, subtracts a dormancy hinge (0.35), a cross-channel penalty (0.12) and 0.08 for a dead graft, and raises the weight on the KL, hinge and cross-channel terms from 0.15 to 1 over the run. Neither paper mentions this. The label terms reward one channel per skill, so part of the higher modularity against dense MLPs, which are trained on cross-entropy and the hinge, is built into the objective.

Lag-10 revisit is 0.813 and 0.799 against a registered limit of 0.02, so most winners return to behavior seen ten or more generations earlier. The best live utility falls. Gemma-3 means over generations 8-13 and 54-59: 0.212 to 0.026, 0.239 to 0.075, 0.225 to 0.022, 0.226 to 0.019, 0.262 to 0.075. The on-topic term falls from 0.32-0.36 to 0.13-0.20. The rising penalty weight may explain this alone.

No random-search arm and no unevolved starting graph was run, so the data do not show that sixty generations help.

Fix: Describe the surrogate, the extra live terms and the annealing. Add a random-search arm with the same number of evaluations. Drop the modularity comparison with dense MLPs, or explain the label terms beside it.

What would show this finding wrong: A random-search or unevolved control with equal evaluations that scores clearly lower on test lift at equal KL.

### P3-E-13. Integrity-32 cannot resolve the differences the text discusses

Severity medium; new. Where: P3 lines 99, 323, 476, 545, 553; M34 lines 429, 582, 665. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma2_2b/runs/seed_42.json and p3_suite_a_gemma2_2b_pilot_v5/runs/seed_42.json, base_integrity and arms.static_caa.integrity_delta_vs_base

Claim: "its Integrity-32 change ranges from -0.056 (LoRA-qv) to +0.013 (LoReFT r=4) on Gemma-3-1B and from -0.025 to +0.006 on Gemma-2-2B" (P3 545)

Evidence: The unedited Gemma-2 model scores 0.6875 in bf16 and 0.750 in float32 on the same 32 items (reasoning part 0.625 and 0.75). That is two items from rounding alone, more than any Gemma-2 difference in the quoted sentence. P3 prints 0.688 at line 323 and 0.750 at line 476 without saying why.

On Gemma-2 seed 42 static CAA is one item above base in bf16 (+0.031) and half an item below it in float32 (-0.016, averaged over eight vectors).

One item is 0.031, and the binomial standard error with 32 items is about 0.08. LoRA's -0.056 is 1.8 items. The graft's "unchanged" score is what an identity map gives, and the graft is one on two seeds per model (finding 1).

Fix: State both base scores and their cause. Drop claims that order arms by Integrity-32, or use a probe with several hundred items.

What would show this finding wrong: A base score that does not change with dtype, or the same ordering on a much larger probe.

### P3-E-14. The Adam against SGD awakening contrast is set by an unstated threshold that scales with each learning rate

Severity medium; raised earlier, still in text. Where: P3 lines 84, 99, 427, 553, 575; M34 lines 533, 925. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/sae_span_graft.py lines 633-712 (line 649 at f6a0756). Data: outputs/paper3/p3_suite_b_*/runs/b1_seed_*.json, step1_awakening and step2_awakening, upstream_off_awaken_frac

Claim: "Adam awakens 100% (Step 1) and 94.8%-99.0% (Step 2) of dense UFR+X off-support weights versus 2.2%-5.0% and 0.8%-2.4% for vanilla SGD" (P3 84)

Evidence: A weight counts as awake when it moved by more than 0.1 times the learning rate: 5e-4 for Adam (rate 0.005) and 5e-3 for SGD (rate 0.05). The bar is ten times higher for SGD, and neither paper says so.

Adam's first step is close to plus or minus the rate for any gradient that is not tiny, so 100% at Step 1 restates Adam's update rule. SGD's mean Step-2 move on Gemma-3, 4.81e-4 (P3 427), is about equal to Adam's threshold. Under one absolute threshold the SGD fraction would be higher. The stored summaries do not let me compute it.

The papers also leave out that upstream off-support weights are already 34.9% (Gemma-3) and 52.6% (Gemma-2) awake at Step 1 under Adam. The rise to 94.8% and 99.0% at Step 2 is therefore not a cascade from zero.

The printed mean moves do survive: 10 and 27 times larger under Adam. The 2026-12-10 review asked for the threshold to be stated (N5, M11). The Step-1 upstream values are new.

Fix: State the threshold, report the distribution of |dW| or fractions at one absolute threshold, and report the upstream fraction at Step 1.

What would show this finding wrong: Fractions under one absolute threshold that keep the same contrast between the optimizers.

### P3-E. Checked and found correct

- Table suite_a: all rows on both models reproduced from runs/seed_*.json.
- Table radial: the smooth, spherical-lock and unbounded rows I recomputed match radial_headroom_ablation in the per-seed files (means and sample SDs). Spherical-lock leakage of 0.4628 and 0.199 is also reproduced.
- Table suite_b1: all 16 cells on both models.
- Tables b2_g3 and b2_g2 (all arms) and Table t6_gen on both models.
- Tables ext_suite_a and ext_suite_b: ratios, win counts, sign-flip p values and paired-t intervals.
- Suite A text numbers at P3 371-373: PPL drift 0.30% and 0.15%, collapse rates 40% and 10%, off-topic exact match, blind fluency, ME-PPL, and p values 0.656/0.281 and 0.875/0.969.
- P3-H2 matched-lift ratios and kill counts as computed in bf16: CAA 5/5 on both models, SAE clamping 3/5 and 5/5.
- P3-H5 plasticity percentages: 53.1, 56.3, 54.5 and 57.4.
- The refutations of P3-H1, H2, H4 and H5 follow from the registered kill rules on both models. The float32 rerun does not change the P3-H4 verdict on Gemma-2.
- "Without gradient access" is correct for the evolution loop: its sensitivities come from forward passes.
- No whole prompt and no whole continuation is shared between train and test in any Suite B2 task (rebuilt from the code).
- The paper states the two-sided floor of 0.0625 at n = 5. No comparison in these suites can reach 0.05 two-sided.
- The graft's orthogonal leakage of 4.2e-7 is correct as an FP32 recomputation. The realized bf16 value in Suite B2 is far larger (0.08 to 0.11 on Gemma-3), and the Suite B2 captions disclose that.
- P3 and the fixed-span half of M34 do not use the 38 dB parity rule, so doubt about that cutoff does not affect these suites.

### P3-E. Not checked

- The proofs and theorem statements of P3, and the pre-flight table.
- The measured size of the oracle-label effect. The estimate in finding 7 rests on linear lift, quadratic KL and no rounding, and no label-free static arm exists.
- Whether "Therefore, by" is exactly three of the four scored Gemma tokens. The 2026-12-15 audit says so; I could not run the tokenizer.
- How much of the dense arms' T0 lift at T6 was kept and how much was relearned from later tasks.
- Float32 values for Gemma-3 and for the other four Gemma-2 Suite A seeds. They have not been run.
- Whether the last 45 generations improve the lift against KL trade-off beyond shrinking the edit. On Gemma-3 the lift term falls to 0.49 and the KL to 0.29 of its early value, where plain scaling would give 0.24, but the bf16 floor makes this comparison unreliable.
- Whether the lag-10 revisit rate partly reflects small shifts that all lie near the null anchor.
- The cause of run-to-run differences on Gemma-2 seed 42, where the graft's lift is 0.0100, 0.0056 and 0.0099 in three runs.
- Whether any code tests the "behavioral parity" claimed for the Suite B1 dense MLP. Its untouched lift starts at 0.0725 against 0.0436 on Gemma-3 and 0.0256 against 0.0106 on Gemma-2.
- The task-adaptive half of M34, except where it reuses the Suite B2 stream.
- The bibliography and the related-work claims.

## P4-E. Paper 4 and the task-adaptive half of the merged draft, evidence

The printed tables are accurate: 932 cells of the four main tables match the stored per-seed files apart from last-digit rounding, and I found one wrong win count. The claims drawn from the tables need major revision. The merged abstract says only a small lead under Adam separates block sharing from random sparsity, but the one lead that holds on every seed and every task is under momentum SGD on Gemma-2-2B. The "27 to 29 times" lower forgetting pairs a different atom budget with each model and falls to 6.2 times for the registered arm on Gemma-3-1B; unconfined edits behind the same router share most of it, and the baselines it uses do much better on the same tasks in Suite B2. The Gemma-3-1B leads over O-LoRA come from one task in six, the dark-matter account and the token-decay "cure" are not supported, and the twelve-task section omits a held-out lift of -0.84 nats for the arm it says leads. What stands is narrower: on Gemma-2-2B recruited atoms end above the O-LoRA arm as run on all six tasks, free edits loop more than confined ones, and decay lowers repetition by removing the edit.

Recommendation: major revision.

### P4-E-1. The merged abstract denies the one block-over-random lead that holds on every task and accepts one that rests on a single task

Severity critical; new. Where: M34 (vault: manuscripts/sae_span_grafting/main.tex) lines 88, 98, 925, against its own line 889 and Table p4:tab:c3_main. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b/runs/c3_seed_*.json and p4_gemma3_1b/runs/c3_seed_*.json, arms shared_ufr_* and shared_randsparse_* (summary fields and last row of acc_matrix)

Claim: "No comparison separates evolved or block-structured topology from matched-sparsity random masks, except a small retention lead inside a shared bank under Adam" (88); "nothing in either series shows that evolved or block-structured topology does better than random sparsity of the same density" (98)

Evidence: Suite C3 compares a mask with one private block per task against a random mask with the same 3,840 edges. On Gemma-2-2B under momentum SGD the block mask is better on 5/5 seeds on all seven measures I checked: current top-1 39.6 vs 36.7%, current lift 1.22 vs 1.08 nats, final top-1 34.7 vs 28.5%, final lift 0.93 vs 0.63 nats, backward transfer -0.050 vs -0.082, backward transfer in lift -0.31 vs -0.47 nats, forgetting KL 0.399 vs 0.610. The +6.2 point lead in final top-1 is positive on all six tasks (+1.9, +9.7, +17.3, +1.6, +5.8, +0.9). It is larger than both Adam leads that the abstract accepts (+6.0 and +3.0). The Adam lead on Gemma-3-1B is one task: T3 ends at 78.6 vs 35.2%. On the mean of the other five tasks the block mask is behind on 5/5 seeds (-1.4 points). In that same cell the random mask is better on 5/5 seeds in final held-out lift (-2.39 vs -3.95 nats) and forgetting KL (3.58 vs 5.21). Line 889 itself prints the +6.20 points and says the advantage is established on Gemma-2-2B. Two limits apply. Of the 6.2 points, 2.9 are already present in current-task accuracy, and no cell reaches the registered +8 points.

Fix: Rewrite lines 88, 98 and 925. Say that in a shared bank one block per task retains more than a random mask under momentum SGD on Gemma-2-2B (+6.2 points, 5/5 seeds, 6/6 tasks) and, in top-1 only, under Adam; that every lead is below the registered +8 points; and that evolved topology was not tested there. Print the per-task values.

What would show this finding wrong: A Gemma-2-2B seed in the c3 files where the SGD random mask ends at or above the block mask in final top-1.

### P4-E-2. On Gemma-3-1B the accuracy leads over O-LoRA and GRACE come mostly from one task, and the five seeds share one set of prompts

Severity high; new. Where: P4 (vault: manuscripts/p4_plasticity_frontier/main.tex) lines 80, 93, 334, 449, 557; M34 717, 832, 923. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b/runs/c1_seed_*.json (last row of acc_matrix, entries 1 to 6 are T1 to T6) and c2_seed_*.json (t12_acc_row). Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:5881

Claim: "It outperforms cumulative O-LoRA (0.341, +3.36 pp, 5/5, p_one=0.03125 ...)"; the hybrid arm beats "GRACE tight by +0.92 pp ... and O-LoRA by +0.94 pp, each on 5/5 seeds"

Evidence: Final top-1 by task, five-seed means, SAE m=64 vs O-LoRA: T1 50.5 vs 24.1, T2 29.7 vs 36.2, T3 76.7 vs 75.6, T4 34.7 vs 36.7, T5 18.3 vs 19.1, T6 14.7 vs 12.7. On the mean of T2 to T6 the SAE graft is behind on 5/5 seeds (-1.25 points). The registered m=256 arm leads by 2.06 points in total, and on T2 to T6 it is behind by 2.34 points, again on 5/5 seeds. O-LoRA loses T1 during the stream (45.5 to 24.1%) and at most 4 points on any other task. A sign-flip test over the six tasks gives two-sided p=0.75 for m=64 and p=1.0 for m=256. In Suite C2 the +0.92 over GRACE is one task (T9, +17.7 points; 5 of 12 tasks positive; p=0.71), and the +0.94 over O-LoRA is positive on 7 of 12 tasks (p=0.46). Every seed uses build_suite_a_dataset(seed=42), one task order and the same 32 test prompts per task. The base model's per-task accuracy is identical on all five seeds. The printed SDs and p values therefore measure training noise only. On Gemma-2-2B the m=256 lead over O-LoRA does hold across tasks (6/6, p=0.031; +10.2 points without T1), but the +2.76 over GRACE there is mostly T5 (+13.1). The leads over LoRA and LoReFT hold on 5 or 6 of 6 tasks for m=64 on Gemma-3-1B and m=256 on Gemma-2-2B.

Fix: Print the per-task table. Say in the protocol that seeds do not resample prompts, tasks or task order. Keep the claimed lead over O-LoRA to Gemma-2-2B unless permuted task orders or fresh prompts confirm it on Gemma-3-1B.

What would show this finding wrong: A seed in which m=64 is above O-LoRA on the T2 to T6 mean, or reruns with permuted task orders in which the Gemma-3-1B lead keeps its size.

### P4-E-3. Most of the low forgetting comes from routing and per-task freezing, which the unconfined arms share

Severity high; raised earlier, still in text. Where: M34 title and lines 88, 98, 923, 933; P4 80, 334, 557. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py 462-491 (controls), 1859-1872 and 2518 (T0 anchors), 1699-1762 (baseline training). Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b and p4_gemma2_2b, runs/c1_seed_*.json (last row of kl_matrix) and summary.json (controls)

Claim: "recruiting atoms per task recovers plasticity to the level of dense PEFT at a fraction of its forgetting" (M34 933)

Evidence: The free-residual arms use the same router and per-task freezing but no SAE span. On Gemma-3-1B their forgetting KL is already 5.6x (r=4) and 6.2x (r=1) below O-LoRA. The registered m=256 span gives 6.2x and is lower than either free arm on only 2/5 seeds. Final top-1 is 35.6 and 36.1% for the free arms and 36.1% for the span. On Gemma-2-2B the free arms give 12.1x and 17.6x of the span's 28.9x. Choosing m=64 adds a further factor of 4.4 to 4.9 on Gemma-3-1B. On the edited tasks T1 to T5 both kinds of arm are near zero because old modules are frozen: exactly zero in 10 of 25 task-by-seed cells on Gemma-3-1B and 20 of 25 on Gemma-2-2B, for both. The printed column averages T0 with T1 to T5. T0 is a base-skill set that is never edited, and it supplies 91% of the m=64 value on Gemma-3-1B and 99.7% of the m=256 value on Gemma-2-2B. So for these arms the column mostly measures false triggers of the router. On T0 alone the ratios to O-LoRA are 7.9x and 6.7x. The router is fitted with protection anchors on T0 training prompts, and no C1 baseline receives T0 data (this asymmetry is new here and is not stated in the text). Routed LoRA, routed LoReFT and random-subspace arms are coded but were off in both runs, and neither text mentions them.

Fix: Split the column into T0 and T1 to T5. Credit routing and freezing with what the free arms share. Run the coded routed LoRA, routed LoReFT and random-subspace controls before crediting the span.

What would show this finding wrong: Routed LoRA or LoReFT with the same router, anchors and freezing that still forgets several times more than the SAE arms, or a random-subspace arm that does much worse than the recruited span.

### P4-E-4. The Suite C1 baselines are much weaker than the same methods on the same tasks in Suite B2, and the reason given is false

Severity high; new. Where: M34 391, 88, 717, 923; P4 80, 93, 334, and P4 675-677 (Table diag_clean anchors) against P4 302-304 (Table c1_main). Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/stress_tasks_p4.py:1287-1296. Data: llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b/runs/seed_*.json and p3_suite_b_gemma2_2b/runs/seed_*.json

Claim: "They differ in their splits: ... the task-adaptive series enforces zero prompt and continuation overlap between train and test, which lowers every method's accuracy" (M34 391)

Evidence: build_suite_c1_stream returns the Suite B2 tasks unchanged, and base accuracy per task agrees within one of 128 tokens. The splits are the same. The training differs. B2 uses 50 steps per task and a three-point learning-rate grid chosen on validation data, and it adapts LoRA and O-LoRA to T0 first. C1 uses 35 or 24 steps and one fixed rate. The same baselines, B2 then C1, final top-1 and forgetting KL. Gemma-3-1B: LoReFT 33.5 then 22.1%, 1.02 then 3.68; LoRA 34.4 then 25.3%, 0.62 then 2.26; O-LoRA 35.9 then 34.1%, 0.56 then 0.77. Gemma-2-2B: LoReFT 33.7 then 20.0%, 0.91 then 4.04; LoRA 35.5 then 16.9%, 0.70 then 3.62; O-LoRA 35.7 then 29.4%, 0.66 then 1.36. P4 shows the gap itself: its seed-42 anchors "on the same splits" give LoReFT 33.9% and KL 1.09. Against the B2 O-LoRA, the SAE lead is +1.5 points on 3/5 seeds on Gemma-3-1B (printed +3.36, 5/5) and +5.7 points on Gemma-2-2B (printed +12.0). The KL ratios are 19.6x and 14.1x (printed 27.2x and 28.9x). The SAE current-task lift is below B2 O-LoRA and LoReFT on 5/5 seeds of both models. Caveat: the SAE arms were not tuned either, so only a rerun at equal budget settles the size. An earlier review noted the protocol gap; the size and the false sentence are new.

Fix: Correct line 391 and state the two training budgets. Rerun the C1 baselines with the B2 steps and tuning, and give the SAE arms the same budget, before quoting a lead or a ratio.

What would show this finding wrong: A difference in prompts between the two task streams, or C1 baselines rerun at the B2 settings that reproduce the printed C1 values.

### P4-E-5. "27 to 29 times" pairs a different atom budget with each model, chosen from test accuracy

Severity high; raised earlier, still in text. Where: M34 88, 923; P4 80, 93, 334. Plan: vault: docs/research/2026-12-08-p4-plasticity-frontier/02_math_and_benchmark_plan.md:318. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b/summary.json and p4_gemma2_2b/summary.json (suite_c1.validation_selection, hypotheses.P4-H1.metrics) and runs/c1_seed_*.json

Claim: "at $27$ to $29$ times lower forgetting KL than O-LoRA"

Evidence: The ratio is 27.2x for m=64 on Gemma-3-1B and 28.9x for m=256 on Gemma-2-2B. At one fixed budget the pairs are 69x and 130x (m=16), 27.2x and 64.2x (m=64), and 6.2x and 28.9x (m=256). The registered arm is m=256 on both models. The registered clause "at least 10x below PEFT" holds on 0/5 seeds on Gemma-3-1B. No validation selection was run (validation_selection.available is false), so m=64 has only its test results to recommend it on Gemma-3-1B. In the twelve-task suite the comparison reverses on Gemma-3-1B: the hybrid arm has a forgetting KL of 1.113 against 0.950 for O-LoRA, worse on 5/5 seeds. M34 923 also calls 37.4 and 41.4% retained accuracy "the level every continual method reaches". That level is current-task accuracy; the baselines retain 17 to 39%.

Fix: Give the registered m=256 result first (6.2x and 28.9x), list the full grid, say that m=64 was chosen after seeing test accuracy, and add the Suite C2 comparison.

What would show this finding wrong: A record dated before the first campaign (committed 2026-12-08 23:39) that fixes m=64 for Gemma-3-1B, or a validation-split choice that picks it.

### P4-E-6. The twelve-task suite does not report that its leading arm on Gemma-3-1B lowers held-out log-probability

Severity high; new. Where: P4 97, 449, 451, 534 and Table c2_main (395-439); M34 832, 834 and Table p4:tab:c2_main. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b/runs/c2_seed_*.json and p4_gemma2_2b/runs/c2_seed_*.json (summary: final_avg_lift_t1_t12, para_lift, final_forget_kl_t1_t11, near_miss_kl, final_avg_top1_t1_t12)

Claim: "dynamic SAE (m=256) paired with hybrid or pure shrinkage-LDA keys leads retained accuracy on both models"

Evidence: The files store held-out lift for every arm. Neither the C2 table nor the text prints it or says that it is left out. On Gemma-3-1B the hybrid arm's final lift is -0.84 nats, which is worse than the unedited model. O-LoRA has +1.00, GRACE +0.13, LoReFT -0.18 and LoRA -0.47. O-LoRA, GRACE and LoReFT are better than the hybrid arm on 5/5 seeds. On unseen paraphrases the lift is -0.82 against +1.01 for O-LoRA (5/5 seeds), and on Gemma-2-2B +0.73 against +1.20 (5/5). On Gemma-2-2B the final lift does favor the hybrid arm over O-LoRA (+1.22 against +1.07, 4/5). The text quotes the forgetting ratio for Gemma-2-2B only. The table shows that on Gemma-3-1B the hybrid arm forgets more than O-LoRA (1.113 against 0.950), and it does so on 5/5 seeds. The quoted key ranking is wrong on Gemma-2-2B: the same trained values with a loose GRACE key reach 29.4%, above LDA (28.9%) and hybrid (28.3%). The scorecard lists near-miss wins over GRACE-loose, LoReFT and O-LoRA and omits WISE, which is better on Gemma-2-2B (0.0425 against 0.0748; hybrid lower on 1/5 seeds).

Fix: Add final-lift and paraphrase-lift columns. Say that on Gemma-3-1B the twelve-task graft gains about one point of top-1 over O-LoRA while losing 1.8 nats of lift and forgetting more. Correct the key ranking and the near-miss sentence.

What would show this finding wrong: A place in either text that reports the C2 lift, or seed files in which the Gemma-3-1B hybrid lift is above O-LoRA's.

### P4-E-7. The dark-matter account is not supported: confined edits loop, overfit and shift the reconstruction error too

Severity high; raised earlier, still in text. Where: P4 80, 95, 387, 551, 557; M34 96, 98, 770, 927. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b and p4_gemma2_2b, runs/c1_seed_*.json (dark_matter_audits), runs/c1_blind_audit.json and runs/c2_blind_audit.json

Claim: "SAE dark matter incurs a measurable overfitting and repetition-looping penalty" (P4 557); "Edits that are not confined show the opposite failure" (M34 927)

Evidence: Constant SAE-span edits also raise trigram repetition above the base: +0.108 (4/5 seeds) and +0.115 (5/5) in C1, and +0.081 (4/5) and +0.286 (5/5) in C2, Gemma-3-1B first. That is 44 to 69% of the free arm's rise. With m=256 on Gemma-3-1B they also have negative held-out lift (-0.56 nats in C1, -0.84 in C2). The free arm's energy outside the top-256 span (73.1 and 84.8%) is below the value for a random direction (77.8 and 88.9%), as the text admits, so the registered 58% threshold tests nothing. The Engels ratio, which measures SAE reconstruction error, rises more for the confined arm on Gemma-3-1B on 5/5 seeds (7.16x against 4.84x). On Gemma-2-2B the two are close (1.96x against 2.09x at relative norms 0.91 and 0.90). "Outside the SAE dictionary" (P4 80, M34 96) is also wrong. The 16k decoder at Gemma-3-1B layer 17 has rank 1,152 = d with smallest singular value 0.571, so every direction lies in the dictionary's span. Engels et al. (arXiv:2410.14670) define dark matter as unexplained variance, which differs from the complement of 256 chosen atoms. What the data do show is a difference of degree: free edits loop more than confined ones on 4/5 or 5/5 seeds and have lower lift.

Fix: State the result as a difference of degree, drop the causal account through dark matter and manifold departure, and write "outside the recruited 256-atom span" in place of "outside the SAE dictionary".

What would show this finding wrong: A comparison at matched edit norm and matched lift in which repetition grows with the out-of-span share of the edit, or confined arms whose repetition equals the base.

### P4-E-8. The token-decay "cure" is the edit fading out, and the "blind fluency pass" repeats the same measurement

Severity high; raised earlier, still in text. Where: P4 80, 95, 274 (section title), 382, 387, 451, 557; M34 88, 98, 769, 770, 927. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:1347-1360. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b and p4_gemma2_2b, runs/c1_blind_audit.json and c2_blind_audit.json

Claim: "This is the one mechanism in the two series that holds without qualification" (M34 927); "exact token-decay cure" (M34 769)

Evidence: With s0=3 and lambda=0.5 the edit has 61% of its size at offset 4, 8% at offset 8 and under 5% from offset 9, the tenth token. Most of the 48 tokens therefore come from the unedited model. Repetition returns to about the base level: 0.189 against 0.198 on Gemma-3-1B, and 0.098 against 0.180 on Gemma-2-2B (lower on 4/5 seeds). Fading the edit from the first token (s0=0) does as well (0.159 and 0.122). Two other measures qualify the result. First, on-topic perplexity rises. In C1 it goes from 23.4 to 27.4 (base 22.2) and from 26.1 to 32.1 (base 22.2); the table prints this and the text never mentions it. In C2 it goes from 39.9 to 41.0 and from 31.2 to 45.1 (base 27.4 on both), and this is not printed. Part of the rise is expected, since loops are easy to predict, but decayed text also stays above the base. Second, the registered concept lift (z_lift_vs_base) is not reported. In C1 under Pythia it falls from +0.44 to +0.17 and from +0.60 to +0.19, on 5/5 seeds of both models. Under GPT-2 there is no consistent change. The pass rate is not separate evidence: a completion passes if trigram repetition is at most 0.15 and NLL is between 1.0 and 6.5, and the NLL clause changes 5 of 4,480 verdicts. Neither text defines this rule. Each C1 rate uses 8 prompts per seed.

Fix: Say that repetition falls because the edit is gone after a few tokens. Report perplexity and concept lift beside repetition. Define the pass rule and stop counting it as separate evidence. Delete "cure" and "without qualification".

What would show this finding wrong: A decayed edit that keeps its concept lift over all 48 tokens at base-level repetition, or a set of completions on which the NLL clause decides more than a few percent of verdicts.

### P4-E-9. The scorecards are not "verbatim ... without post-hoc revision", and the registered rerun repeats a campaign already seen on the same seeds

Severity high; raised earlier, still in text. Where: P4 80, 91, 512, 517; M34 391, 896, 916, 983. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b/summary.json and p4_gemma2_2b/summary.json (deviations_from_registered_plan, hypotheses.*.criteria), compared with the same files at commit 75e4bb3 under llm_efe_picbreeder/outputs/p4_gemma3_1b and p4_gemma2_2b. Plan: vault: docs/research/2026-12-08-p4-plasticity-frontier/02_math_and_benchmark_plan.md:318-322

Claim: "Verbatim pre-registered hypothesis scorecard ... evaluated strictly against pre-run thresholds without post-hoc revision"; "Every verdict is reported against the original criteria" (M34 896)

Evidence: The stored summary lists nine deviations from the plan and marks four as post hoc (D3, D4, D5, D7, dated 2026-12-09). New here: these four came after a complete five-seed campaign on the same seeds, committed 2026-12-08 23:39. One of them changed a result. The registered H4 overlap test (clean-gate block mask below 15%, random mask above 85%) is stored as passed on both models in the first campaign and as failed on both in the reported one, because D5 scores live overlap. So "on Gemma-2-2B, P4-H4 meets none of its three pass criteria" (P4 80, M34 916) is false for the registered text. The reported runs of 2026-12-11 and 12 repeat the first campaign: every verdict is the same, and no arm mean moves by more than 1.5 points of final top-1. They are not independent evidence. P4 91 mentions an earlier campaign but not that the seeds are the same. M34 says nothing about it for the task-adaptive half. The preflight dormancy gate was also changed after it returned NO-GO (docs/stage2-decisions_2026-12-09.md, addendum 2026-12-10). That note says the manuscript discloses this, and neither does. The scorecards omit failed clauses: H1's 15-point lead and, on Gemma-3-1B, forgetting KL at most 0.10; H2's 78% current accuracy (35.5 and 39.1% measured); H3's forgetting KL at most 0.15. Most changes made the test stricter, and all five overall verdicts are unchanged.

Fix: Replace "verbatim" and "without post-hoc revision" by a dated list of the nine deviations and the gate change. Score H4 under the registered text as well, list every failed clause, and state in both papers that the reported run repeats an earlier one on the same seeds.

What would show this finding wrong: A version of the plan dated before 2026-12-08 23:39 that contains the live-overlap criterion and the null clauses, or a campaign on fresh seeds.

### P4-E-10. Three failures are blamed on 70% targets, but only one of those hypotheses has a 70% target

Severity high; new. Where: P4 80, 91; M34 896, against M34's own verdict table at line 917. Plan: vault: docs/research/2026-12-08-p4-plasticity-frontier/02_math_and_benchmark_plan.md:318, 320, 322

Claim: "The ceiling hypotheses P4-H1, P4-H3, and P4-H5, whose 70% targets were set from an earlier verbatim-split diagnostic, therefore fail" (P4 80); "the failure of those three is in part a failure of the targets" (M34 896)

Evidence: The plan sets 70% for H1 only. H3 is registered at 68% with a kill at 60%. H5 has no accuracy target. It asks the 32k Matryoshka SAE for at least 3 points more m=256 coverage and lower coherence than the 16k SAEs. It fails that clause directly: coverage is 0.390 against 0.397 (0/5 seeds), and the m=64 operator norm is 1.107 against 1.101 for the L0=71 dictionary. M34's own table gives this as the decisive evidence ("Matryoshka alignment does not exceed the 16k SAE"). The scorer also fails H5 whenever H1 or H3 fails (deviation D6), but the coverage clause is enough alone. H1 on Gemma-2-2B would fail without any accuracy target too, because its WikiText-2 KL of 0.0161 is above the registered kill value of 0.01. The sentence blames a badly set threshold for a refuted claim about SAE architecture.

Fix: Say that H1 and H3 fail accuracy targets of 70% and 68%, that H1 on Gemma-2-2B also fails on collateral, and that H5 is refuted on coverage and coherence.

What would show this finding wrong: An accuracy clause in the registered H5 row of the plan.

### P4-E-11. The Suite C3 "UFR" is a hand-written mask with one private block per known task

Severity high; raised earlier, still in text. Where: P4 title, 97, 457, 557; M34 88, 925. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dynamic_sae_graft.py 526-616 (mask loop at 561-564) and 716-750 (populate_task_slot); p4_runner_core.py 4162-4175

Claim: "block-structured UFR retains more accuracy than matched-edge random sparsity"; P4 title: "High-Plasticity UFR Modularity"

Evidence: The mask is filled by a loop over the task index t. Task t gets its own 16 inputs, 8 hidden units and 64 atoms, and no edge joins two tasks. populate_task_slot then writes task t's key, read basis and SAE atoms into slot t. Nothing is evolved, grown or selected. In the random mask 94% of cross-task pairs are connected by construction. The comparison is therefore parameter isolation with known task labels against no isolation. That is a known approach to forgetting: PackNet (Mallya and Lazebnik, arXiv:1711.05769) and hard attention to the task (Serra et al., arXiv:1801.01423) give each task its own masked part of one network. Neither paper is cited in P4 or M34. The result can support "a private block per task forgets less". It cannot support a claim about Unified Factored Representations, which elsewhere in this series are attributed to evolution.

Fix: Rename the arm, for example "one block per task". Say that task labels define the blocks, cite the parameter-isolation work, and take UFR modularity out of the P4 title unless an evolved or discovered mask is tested.

What would show this finding wrong: Code showing that the C3 block mask came out of evolution, or an arm whose blocks are not aligned with the task labels and that keeps the advantage.

### P4-E-12. "Matched-plasticity Momentum-SGD" is one fixed learning rate, and plasticity is not matched

Severity medium; raised earlier, still in text. Where: P4 254, 271, 506, 557; M34 380, 417, 889. Configs: llm_efe_picbreeder/configs/p4_gemma3_1b.yaml:126-127 and p4_gemma2_2b.yaml:141-142. Code: p4_runner_core.py:479, 491, 1821. Data: summary.json suite_c3.lr_sweep and runs/c3_seed_*.json in both outputs/paper4 model folders

Claim: "Replacing Adam with matched-plasticity Momentum-SGD tests Theorem ...'s gate-leak amplification law"

Evidence: One rate (0.080) is used for every topology and both models. It was already in the first config commit (03d568b, 2026-12-08), and I found no tuning record. The registered plan asks for momentum SGD "tuned for matched CurT1". Current top-1 under SGD minus Adam is -1.4 and -1.5 points for the block mask, -3.4 and -5.4 for the random mask, and +1.3 and +0.8 for the dense bank. Part of the block mask's SGD lead over the random mask is therefore learning and not retention: 2.9 of 6.2 points on Gemma-2-2B and 1.9 of 2.2 on Gemma-3-1B. The gain from SGD is not specific to block structure. Forgetting KL falls 9.3x (block), 5.6x (random) and 5.0x (dense) on Gemma-3-1B, and 1.5x, 1.2x and 2.3x on Gemma-2-2B, where dense gains most. The theorem needs updates that are linear in the gradient, but training clips the gradient norm at 2.0, which the text does not say. The text mentions a "Suite C3 learning-rate sweep"; the stored sweep has one rate per optimizer. A three-point grid is coded and was not run.

Fix: Call it momentum SGD at one fixed rate. Run the coded grid for each topology and compare arms at equal current-task accuracy. Disclose the clipping and drop the reference to a sweep.

What would show this finding wrong: A stored sweep with more than one rate per optimizer, or topology arms whose current accuracies agree within seed noise.

### P4-E-13. The win count for Gemma-3-1B under momentum SGD is 3/5, not 2/5

Severity medium; new. Where: P4 80, 97, 506, 540, 557, 727; M34 889, 925, 1006, 1480; also PUBLICATION_ROADMAP.md:65. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b/runs/c3_seed_*.json, final_forget_kl_t0_t5; summary.json hypotheses.P4-H4.metrics.ufr_vs_rsp_sgd_fkl

Claim: "under Momentum-SGD, UFR forgets less than random sparsity on 5/5 seeds on Gemma-2-2B but on only 2/5 on Gemma-3-1B"

Evidence: Forgetting KL for seeds 42, 137, 256, 512 and 1024 is 0.569, 0.122, 0.787, 0.634 and 0.687 for the block mask, and 0.687, 0.562, 0.602, 0.610 and 0.719 for the random mask. The block mask is lower on seeds 42, 137 and 1024, which is 3/5. The stored field wins_a_gt_b=2 counts the seeds where the block mask is higher. The table caption says that wins count the favored sign, so the printed 2/5 has the sign reversed. The error is in the P4 abstract and conclusion, both extended tables and both scorecards. I rank it MEDIUM because the p value (0.3125), the interval and the conclusion that no advantage is established on this model are unchanged.

Fix: Change 2/5 to 3/5 in every place listed.

What would show this finding wrong: A third seed on which the block mask's final_forget_kl_t0_t5 is higher than the random mask's.

### P4-E-14. Seven statements about protocol and statistics disagree with the stored records

Severity medium; new. Where: P4 80, 89, 91, 271, 329, 449, 451, 554, 640, 667, 739, 744; M34 417, 712, 832, 834, 1393, 1420, 1492, 1497. Configs: llm_efe_picbreeder/configs/p4_gemma3_1b.yaml:46, 53, 70 and p4_gemma2_2b.yaml:62, 69. Data: outputs/paper4 summary.json files, runs/c1_seed_*.json and runs/c2_seed_*.json (n16_scaling_probe)

Claim: For example: "these values motivated the design" (clean diagnostic, P4 667, M34 1420); "grow modestly as predicted by Theorem ...'s logarithmic threshold schedule" (P4 451, M34 834)

Evidence: (a) New. The clean diagnostic cannot have motivated the design. The plan was committed 2026-12-08 and the reported runs ended 2026-12-12. The clean diagnostic was first run on 2026-12-15, and its stored summary is dated 2026-12-20. Only the leaky version came first. (b) P4 554 gives the key weight as omega=0.5; both configs use 0.35. (c) use_union_bound is false in both configs, so the thresholds do not follow the quoted schedule, which is built for a 1% rate. The hybrid router's WikiText-2 false-trigger rate at N=16 is 8.1 and 2.5%. (d) "Identical rho=1.0 ... zero per-model radius retuning" has an exception: the Gemma-3-1B multi-layer arm runs at 0.50. (e) "5/5 seeds" for paraphrase route recall and pair collisions is one number repeated, since these values have zero SD across seeds. (f) New. "Every continual method ... reaches only 38%-41% current-task accuracy" is false for WISE (31.2 and 36.7%), and on Gemma-3-1B for GRACE (34.4%) and SAE m=64 (37.4%). The Figure c1_frontier caption puts the SAE grafts above all baselines, but m=16 on Gemma-2-2B is at 29.0% against 38.6% for GRACE. (g) New. The Spearman p values treat 31 rows as independent, but five are key swaps on the same trained weights. Collapsed to 14 suite-by-family units the coefficients are 0.71 (p=0.006) and 0.67 (p=0.013). The association stands; p=4.4e-6 does not. Items (b) to (e) were raised earlier and are still in the text.

Fix: Correct each sentence. For (a), say that the clean diagnostic was run after the campaign as a check. For (g), give the collapsed coefficients and p values.

What would show this finding wrong: A clean-split diagnostic output dated before 2026-12-08, a run config with omega=0.5 or use_union_bound true, or non-zero seed variance in the route-recall field.

### P4-E. Checked and found correct

- Tables c1_main (364 cells, both manuscripts), c1_dm_gen (194), c2_main (192) and c3_main (182) match the per-seed files. Fifteen c1_main cells differ by one unit in the last digit from double rounding.
- Table ext_stats: means, differences, exact sign-flip p values, bootstrap intervals and win counts reproduce, except the one count reported as a finding.
- Table diag_clean: all 100 values I compared match the stored diagnostic summary and its anchors. Table preflight matches llm_efe_picbreeder/outputs/paper4/p4_phase0_preflight/PHASE0_PREFLIGHT_REPORT.md.
- Token decay lowers trigram repetition of the free-residual arm on 5/5 seeds of both models in Suites C1 and C2. For the SAE arm it does so on 5/5 and 5/5 seeds in C1 and on 4/5 and 5/5 in C2.
- Repetition values and pass flags recomputed from the stored completions equal the stored values.
- On Gemma-2-2B the m=256 graft beats the C1 O-LoRA arm in final top-1 on 5/5 seeds and 6/6 tasks (+12.0 points), and by 10.2 points without T1.
- The isotropic expectations (0.471 and 0.778; 0.333 and 0.889), the two-hop percolation value (94.6% in theory, 94.0% measured), the 95.5% random-mask overlap and the z values 3.577, 3.766 and 3.841 are right.
- The two cross-model Spearman coefficients (0.548 and 0.723) reproduce, and the association survives permutation within suites and collapse to 14 suite-by-family units.
- The guard statement holds: 7,160 guarded calls per model, one trigger on Gemma-3-1B in the WISE near-miss evaluation, and none on Gemma-2-2B.
- The Paper 4 figures in both manuscripts are byte-identical to the repository copies and agree with the tables. The caption of c1_frontier overstates one panel, as noted in the last finding.
- Established items M34-a and M34-b agree with the files. M34-b (larger Engels factor for the SAE-span arm) holds on 5/5 Gemma-3-1B seeds.

### P4-E. Not checked

- The proofs of the four theorems, the numerical-verification table and most of the bibliography.
- Whether routed LoRA, routed LoReFT, random-subspace or equally tuned baselines would close the gaps. These arms were never run, so I do not know.
- Whether the Gemma-3-1B leads depend on task order. Only one order was run.
- How often the gradient clip at 2.0 fired. It is not logged.
- The size of the leaked gradient relative to the 0.15 limit in Theorem 4.
- How faithful the GRACE and WISE ports are to their papers.
- Why confined edits loop. The stored data do not separate edit size, lift and out-of-span share.
- Per-seed files of the first campaign. I compared its arm means and verdicts only.
- The Suite C2 sample excerpts printed in the appendix.
- The Paper 3 half of M34.
- The 38 dB cutoff. It is a Paper 1 and Paper 2 parity rule and does not appear in P4 or M34.

## P34-T. Papers 3 and 4 and the merged draft, mathematics

Three numbered results are false as stated: p4:thm:darkmatter part 2, p4:thm:darkmatter part 3 and p3:thm:ufrx part 1. The lead's counterexample to darkmatter part 2 is valid. p4:thm:routing is false for the router it defines, although M34 line 1019 says it holds as stated. What stands is the algebra: the cap geometry, the Fisher and tail-KL bounds, the BALD and EoT identities, Adam's 0.744 step, the minimum-norm ratio, the Beta law and the conduit probability. The experiments do not support the uses made of the theory: the control behind "Theorem plasticity explains the eight-atom ceiling" never enlarged the edit, and in Suite B1, the only test of "zero forgetting", the sparse graft lost 94% (Gemma-3) and 98% (Gemma-2) of its lift on the untouched skills. The tail-KL bound and a corrected ufrx part 1 are worth keeping as theorems. The capped span, the EFE result, the Adam step and the conduit count can become remarks. The plasticity, dark-matter and routing theorems, span part 3, and ufr part 1 with the leak half of part 3 can be cut.

Recommendation: major revision.

### P34-T-1. The merged abstract's topology claim is contradicted by its own Suite C3, and P4's abstract prints 2/5 where the data give 3/5

Severity critical; new. Where: M34 l.88, 98, 889, 925, 1006, 1480; P4 l.80, 97, 506, 540, 557, 727. Data: llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b and p4_gemma3_1b, runs/c3_seed_*.json and summary.json

Claim: M34 abstract: "No comparison separates evolved or block-structured topology from matched-sparsity random masks, except a small retention lead inside a shared bank under Adam." P4 abstract: UFR forgets less "on only 2/5 on Gemma-3-1B".

Evidence: Gemma-2-2B, momentum SGD, block UFR against random sparse at equal edge count. Final top-1 is 0.347 against 0.285, a lead of +0.0620 on 5/5 seeds. Forgetting KL is 0.399 against 0.610, lower on 5/5 seeds. Exact one-sided p is 0.03125 for both. Keys: arms.shared_ufr_momsgd and arms.shared_randsparse_momsgd, summary.final_avg_top1_t1_t6 and final_forget_kl_t0_t5. This is the largest retention lead in the suite; the Adam leads are +0.0604 and +0.0297. Under Adam on Gemma-2-2B, UFR also forgets less on 5/5 seeds (0.608 against 0.754). M34 l.889 prints the SGD numbers that its abstract denies. Line 98 ("nothing in either series shows that evolved or block-structured topology does better") is false for the same reason. The abstract thus omits the one result that p4:thm:ufr part 3 predicts, a wider lead under SGD. Second error: on Gemma-3-1B under momentum SGD the UFR minus random forgetting differences for seeds 42, 137, 256, 512, 1024 are -0.118, -0.440, +0.185, +0.024, -0.033. UFR is lower on 3 of 5 seeds. In summary.json, hypotheses.P4-H4.metrics.ufr_vs_rsp_sgd_fkl.sign_flip has wins_a_lt_b = 3 and wins_a_gt_b = 2. The text took the wrong key. The printed p_one of 0.3125 is the p for the direction with 3 wins.

Fix: State in the abstract and at l.98 that the shared bank separates block structure from random sparsity in retained accuracy under Adam on both models, and in both accuracy and forgetting under momentum SGD on Gemma-2-2B. Limit the negative claim to evolved sparse DAGs. Replace 2/5 by 3/5 at every place listed.

What would show this finding wrong: A Suite C3 file in which any Gemma-2-2B seed reverses sign under momentum SGD, or a stated convention in which the higher forgetting KL counts as a win.

### P34-T-2. The radius-only control never enlarged the edit, so the claim that Theorem plasticity explains the eight-atom ceiling has no test

Severity high; new. Where: M34 l.660, 676, 692, 990, 1081; P4 l.190, 277, 293, 309, 524. Code: src/llm_efe_picbreeder/plasticity/p4_runner_core.py l.960-974, 2530, 2536; scripts/run_p4_plasticity_diag.py l.668. Data: outputs/paper4/*/runs/c1_seed_*.json, arms.l1_radius_only_k8_rho100

Claim: "Part 2 directly explains the eight-atom ceiling ... Raising rho inside fixed D_8 fails because over 99% of perturbation energy sits orthogonal to g_t." Also: "radius-only expansion to rho=1.0 stays at 22.6% and 23.8% ... consistent with Theorem plasticity."

Evidence: The arm raises only the cap. The gain that sets the edit size stays at rho_cal (0.0255 and 0.065). The cap was not binding: one channel at |f| = 1 gives a relative edit norm of 0.0187 with cap 0.0382 and 0.0204 with cap 1.0. Everywhere else the gain scales with the radius: Table p3:tab:radial (caption), the shared bank (dynamic_sae_graft.py l.697), and the pre-run diagnostic (gamma_tilde = rho/1.5). With that rule the same channel gives 0.49. Stored result: top-1 equals the unedited base exactly in 9 of 10 runs (0.22526 and 0.23828), lift is at most 0.0103, and lift and forgetting KL are exactly 0 on Gemma-3 seed 512 and Gemma-2 seed 1024. The paper's own tables contradict the explanation. Table p4:tab:diag_clean (one seed, gain scaled): fixed K=8 at rho=2.0 reaches current top-1 0.255 and lift +0.338; a K=8 dense MLP at rho=1.0 reaches 0.283 and +0.458; eight atoms chosen per task (m=8, l.1436) reach 0.333 and +0.608. The rho_cal anchor there is at 0.223. Table p3:tab:radial raises lift from +0.0235 to +0.1539 by raising rho. The theorem does not predict a plateau either: the optimum in part 1 is linear in rho. Under isotropy an m=16 span gains only a factor 1.41 over m=8, yet registered lifts are +0.821 against +0.004. The m=16 optimum is also 98.6% orthogonal to g_t. The eight atoms were selected for causal output effect (M34 l.398), so the independence assumption fails, and no script measures cos(theta). The non sequitur was raised on 2026-12-09; the inert control is new.

Fix: Rerun the arm on five seeds with gamma_tilde = rho/1.5 and add a five-seed K=8 per-task arm. Delete "directly explains" and the "Verified: radius-only" entry in the scorecard. Until then, say what was tested: eight atoms, a cap of 3.8% or 9.75% of the residual norm, a 16-dimensional read and 61 to 97 parameters together. The abstract cannot assign the ceiling to the span alone.

What would show this finding wrong: A code line that rescales gamma_tilde for l1_radius_only_k8_rho100, or a logged relative edit norm for that arm far above 0.05.

### P34-T-3. The single-skill edit erases the skills it was meant to spare, and Tables B1 and B2 present this as low forgetting

Severity high; new. Where: M34 l.88, 276, 508-514, 536, 544, 557-564, 648, 923; P3 l.84, 292, 402, 430, 438, 541. Data: outputs/paper3/p3_suite_b_gemma3_1b/runs/b1_seed_*.json (suite_b1.cells.*.untouched_pre_lift, untouched_post_lift), p3_suite_b_gemma2_2b/runs/b1_seed_*.json (suite_b1.matrix.*.untouched_lift_t0, untouched_lift_after), runs/seed_*.json (suite_b2 lift matrices)

Claim: "sparse-DAG UFR (Adam) forgets 1.43x less than dense UFR+X"; abstract: "A graft held to eight fixed SAE atoms forgets 20 to 35 times less than a dense adapter on the same span".

Evidence: Theorem ufrx part 1 predicts zero forgetting. Suite B1, compatible edit, Adam, five-seed means of log-probability lift on the seven untouched skills, before and after. Gemma-3: sparse DAG +0.0436 to +0.0027 (6% kept), random mask +0.0459 to +0.0014, dense UFR+X +0.0436 to +0.0026. Gemma-2: sparse DAG +0.0106 to +0.0002 (2% kept). The dense MLP under SGD keeps 94% and 74%. After the edit the Gemma-3 sparse graft's KL to the base model is 0.0004, against 0.0003 with no adapter. The forgetting KL of 0.0021 is therefore the KL of removing the whole graft. In lift, the sparse DAG loses more than dense UFR+X on 4 of 5 Gemma-3 seeds (means 0.0409 and 0.0410). The float32 rerun on Gemma-2 shows the same loss (+0.0111 to +0.0004). Suite B2, base-skill lift from T0 to T6 on Gemma-3: sparse Adam +0.0427 to +0.0028 (7%), dense UFR+X Adam +0.0427 to +0.0265 (62%), dense MLP 1.2k +0.0697 to +0.0429 (62%). Mean final lift over T0 to T5 is -0.0011 nats for the sparse DAG and +0.016 to +0.039 for the dense arms. The 20 to 35 ratio measures how little the sparse graft ever changed the output. The KL counts change and not loss: O-LoRA's T0 lift rises from -0.68 to +0.35 and is booked as 1.49 nats of forgetting. That start value also contradicts the "matched T0 parity" of l.544. A likely cause is the dormancy hinge, which is active at initialization on 1 to 7 channels in every seed. I did not isolate it.

Fix: Report lift before and after for every arm beside the KL, and call the KL output change. Say that the sparse graft does not retain its base skills. Remove or qualify "forgets 20 to 35 times less". Run Suite B1 once with lambda_dorm = 0 to find the cause.

What would show this finding wrong: Stored untouched_post_lift for the sparse DAG close to untouched_pre_lift on most seeds.

### P34-T-4. p3:thm:ufrx part 1 is false as stated because the edited channel may fire on the other skill's prompts

Severity high; raised earlier, still in text. Where: M34 l.274-276, proof l.1126; P3 l.290-292, proof l.629. Plan: Research/docs/research/2026-12-07-ufr-adapter-grafting/03_math_grafting_theory.md l.269

Claim: "every parameter outside A_j receives exact zero gradient. If A_j and A_k are disjoint, channel k is bit-invariant and unseen-skill forgetting KL is identically zero"

Evidence: Counterexample that satisfies every hypothesis. Two channels with disjoint sub-circuits: f_1(u) = w_1 u_1 and f_2(u) = w_2 u_2, weights (0.5, 0.8), tau_gate = 0.15, margin 0.10, orthonormal atoms, smooth cap, linear-softmax tail. Skill-1 prompt u = (1, 0), off-topic prompt (0.05, 0.05), skill-2 prompt (0.6, 1). Channel 2 is 0 on skill 1. The off-topic maximum of |f| is 0.04 before and after. Sixty Adam steps at 0.005 on skill 1 move w_1 from 0.500 to 0.771 and leave w_2 unchanged. The KL on the skill-2 prompt is 0.047. Under SGD at 0.05 it is 0.56. The theorem says 0. Its overlap bound also gives 0, because it sums channel k only. The reason is that f_1 = 0.6 w_1 exceeds 0.15 on the skill-2 prompt. The cap is a second coupling: channel 2's injected amplitude falls from 0.858 to 0.851 although f_2 did not change. The first sentence also fails after step 1 when sub-circuits overlap: if f_2 = 0.30 tanh(w u) shares w with channel 1, channel 2 opens on skill 1 once w passes 0.549 and sends gradient outside A_1. The author's plan states the missing condition, with the maximum taken over D_k and D_off. The manuscript dropped D_k. Part 4 ("lifting its forgetting") contains no inequality, and the measured ratios are 0.80 and 1.01.

Fix: Add: on every grafted token of D_k, |f_j| <= tau_gate at time 0 and after the edit, or more generally phi(f_j) unchanged there. Restrict the zero-gradient sentence to disjoint sub-circuits or to step 1. Sum the overlap bound over all channels with the factor 1+(K-1)mu(D). Then report how often the condition held in Suite B1.

What would show this finding wrong: A hypothesis in the printed statement that keeps f_j inside the deadzone on D_k.

### P34-T-5. p4:thm:darkmatter part 2 is false; the lead's counterexample is valid

Severity high; raised earlier, still in text. Where: M34 l.352, proof l.1341; P4 l.211, proof l.588

Claim: With active support D_act(h') orthogonal to dh_perp, "||h' - h_SAE(h')|| >= ||dh_perp|| - eps_0 ||h||"

Evidence: I built the SAE explicitly: tied ReLU encoder, zero bias, orthonormal atoms d1 and u. Take h = d1 + 0.7u. Both atoms are active, h is reconstructed exactly and eps_0 = 0. The task dictionary is span(d1). The edit -0.7u lies in its complement. Then h' = d1, only d1 is active, and it is orthogonal to the edit. The residual is 0 and the claimed bound is 0.7. The step that fails is the last one in the proof, ||P_act^perp h|| <= eps_0 ||h||. P_act projects on the atoms active at h'. eps_0 controls h only against the atoms active at h. Here the two sides are 0.7 and 0. Weakest repair: put v = dh_perp/||dh_perp||. The hypothesis makes v orthogonal to the atoms active at h', and v is orthogonal to dh_par by construction. If b_dec = 0 or v is orthogonal to b_dec, the residual is at least |<v,h'>| = | ||dh_perp|| + <v,h> |. The stated bound therefore holds whenever <v,h> >= -eps_0 ||h||, that is, when the edit does not cancel more than eps_0 ||h|| of h. This is sharp when ||dh_perp|| >= -<v,h>, because the SAE may reconstruct everything in h' except its component along v. It is implied by dh_perp orthogonal to the atoms active at h. In 18,948 random JumpReLU cases the repaired inequality never failed. The stated bound failed once, with <v,h> below -eps_0 ||h||. The term dh_par that the proof drops is harmless for the same reason. The part also explains nothing: from Table p4:tab:c1_dm_gen the bound is 0.441*sqrt(0.003) - 0.096 = -0.07 for the Gemma-3 SAE-span arm, whose measured ratio is 0.687, above the free arm's 0.465.

Fix: Add the hypothesis <v,h> >= -eps_0 ||h|| (or dh_perp orthogonal to the atoms active at h) and v orthogonal to b_dec, or replace the bound by | ||dh_perp|| + <v,h> |. Better, cut the part, since no experiment uses it.

What would show this finding wrong: A hypothesis in the statement that ties the atoms active at h' to those active at h, or an error in the four-line computation above.

### P34-T-6. p4:thm:darkmatter part 3 assumes its recursion, and its KL bound is false for a tail with attention

Severity high; raised earlier, still in text. Where: M34 l.336-339, 353-359, proof l.1343, ledger l.1378-1379; P4 l.212-219, 590. Code: trigger_routing.py l.318-326, dark_matter_audit.py l.1235-1240

Claim: Persistent injection "leaves a permanent floor" and "diverges for gamma_AR >= 1"; under decay the KL at step s is at most (1/4) L^2 rho^2 ||h_s||^2 exp(-2 lambda max(0, s - s_0)). P4's abstract lists this among four theorems "we prove".

Evidence: (a) The recursion is introduced by "Model ... by" and is an inequality. delta_s = 0 satisfies it for every gamma. It gives upper bounds only, so "floor" and "diverges" do not follow. (b) The KL line bounds step s by the edit at step s alone. The code injects the prompt tokens and the first s_0 generated tokens at full strength and generates with use_cache=True, so later steps still attend to them. Counterexample: z_s = W times the mean of h'_t over t <= s, with rho = 1, lambda = 0.5, s_0 = 3. At s = 20 the KL is 6.5e-2 and the stated bound is 9.9e-7. At s = 40 they are 1.7e-2 and 1.5e-15. (c) For gamma >= 1 decay does not stop the drift in the paper's own model. With eta = 0.25, delta_0 = 0.35 and 47 steps I reproduce the ledger (1.666, 1,435x, 126.3). The decayed value at gamma = 1.08 is 46.5 and still grows 8% per step. The ledger does not say so. (d) The source term is the edit outside the dictionary. The SAE-span arm has almost none (sin^2 = 0.003 and 0.002) and still loops: repetition 0.306 against 0.198 for the base on Gemma-3 and 0.295 against 0.180 on Gemma-2. Decay lowers it to 0.148 and 0.132. The recursion therefore does not explain the looping. (e) The h-tilde in the bound is never defined.

Fix: State upper bounds only. Replace the KL line by (1/4) L^2 rho^2 times the sum over t <= s of alpha(t)^2 ||h_t||^2, which does not decay to zero. Say that the decay result needs gamma < 1. Present token decay as switching the edit off after the target window, which is what is measured.

What would show this finding wrong: A tail or a generation path in which the logits at step s do not depend on residuals at earlier positions.

### P34-T-7. p4:thm:routing is false for the router it defines, and two "as the theorem predicts" sentences are wrong

Severity medium; raised earlier, still in text. Where: M34 l.832, 834, 1019, 1086-1094, proof l.1347-1349; P4 l.224-234, 449, 451, 594-596. Code: configs/p4_gemma3_1b.yaml l.53, p4_gemma2_2b.yaml l.69, p4_runner_core.py l.3448-3449, 3485. Data: outputs/paper4/*/summary.json, suite_c2.n16_scaling_probe

Claim: "Each of the three results in this appendix holds as stated"; "As Theorem routing predicts, tight GRACE collapses"; false triggers "grow modestly as predicted by Theorem routing's logarithmic threshold schedule (z = 3.577 to 3.766 to 3.841)"

Evidence: (a) The recall bound ignores the firing rule. With one key and one anchor on the same key, beta doubled and gamma_0 = 1, the module never fires. Recall is 0 and the bound is 0.9997. (b) The pairwise bound needs a sub-Gaussian proxy for the projection on mu_i - mu_j. The theorem assumes proxies for scores. Counterexample: key cosine 0.99, equal thresholds, phi = (sqrt(1-x^2), x) with x = 0.05 or -0.01 at probability 1/2 each. Half the prompts route to j. The score proxy is 0.00272 and the stated bound is 1.8e-12. (c) The off-topic bound needs tau_i >= mu_off,i. (d) The schedule was not used: use_union_bound is false in both registered configs. The z values are computed from N and alpha in the script. One probe arm had it on, and all its metrics equal those of the arm without it on both models. That arm triggers on 6.6%, 6.6% and 8.1% of WikiText tokens on Gemma-3 and 1.0%, 1.4% and 2.5% on Gemma-2, against the design value of 1%. (e) A lower bound on recall cannot predict a collapse. In the same table the tight ball key on the same trained values has recall 0.613 on Gemma-3, above the hybrid's 0.525 (l.795, l.791). (f) Every routing metric is identical across the five seeds, so "5/5 seeds" for recall is one observation.

Fix: State recall for the marginal event s_i > tau_i, or subtract the anchor and competitor terms. State the proxy per unit length along mu_i - mu_j. Add tau_i >= mu_off,i. Delete both "as predicted" sentences and "holds as stated". Report the measured trigger rates against alpha, and give n = 1 for routing metrics.

What would show this finding wrong: A registered config with use_union_bound true, or a definition of recall in the paper that excludes anchors and competing keys.

### P34-T-8. p4:thm:ufr part 3 is a scaling argument used outside its range, and the SGD gain is not specific to UFR

Severity medium; raised earlier, still in text. Where: M34 l.371-382, 889, proof l.1355-1359; P4 l.245-256, 506, proof l.602-606. Data: outputs/paper4/*/runs/c3_seed_*.json

Claim: "Adam's sign-like normalization amplifies O(p_leak) leaked block-i gradients back to full step size" and SGD suppresses them "quadratically as O(p_leak^2 rho^2)"; Suite C3 "tests Theorem ufr's gate-leak amplification law"

Evidence: (a) The leak half has no proof. The Adam claim needs the leaked gradient in every batch with one sign. If it is present in a fraction p of steps, the Adam step is sqrt(p) times eta (0.63 at p = 0.4, 0.39 at p = 0.15, simulated). (b) The theorem covers p_leak < 0.15. p_leak is never measured. The reported 0.400 and 0.333 are support overlaps of W_2. (c) The Adam to momentum-SGD drop in forgetting KL is general. Gemma-3: 9.31x for UFR, 5.64x for random sparse, 4.96x for dense. Gemma-2: 1.52x for UFR, 1.24x for random sparse, 2.31x for dense, with dense above UFR on 4 of 5 seeds. Line 889 gives neither the random-sparse drops nor the Gemma-2 dense drop. (d) New: the identity in part 1, KL = (1/2) dtheta' H dtheta + O(|d(dh)|^3), is false where the Jacobian vanishes. That is the case for every atom inside the deadzone. For f = w_2 tanh(w_1) at the origin with step e in both weights, H = 0 and KL/|d(dh)|^3 is 50 at e = 0.1 and 5,000 at e = 0.01. The O(rho^2) upper bound survives through the Lipschitz estimate. (e) The first half of part 3 is correct for clean inputs only if sigma(0) = 0, there is no bias, and the dormancy hinge gives no gradient. The Suite C3 loss includes the hinge with weight 1.

Fix: Keep the exact zero for disjoint blocks, with its conditions, as a remark. Move the leak argument to the discussion as a heuristic. Print the drop for all three topologies. Write part 1 with the finite change d(dh) in place of J dtheta, or add O(|dtheta|^3).

What would show this finding wrong: A measured p_leak below 0.15 in Suite C3, or per-seed files in which only UFR improves under momentum SGD.

### P34-T-9. "All three hold in the experiments" is not supported for any of the three fixed-span results

Severity medium; new. Where: M34 l.133, 185, 231, 532-533, 538, 557-558, 590-591, 925; P3 l.99, 170, 216, 426-427, 553. Code: sae_span_graft.py l.648-649. Data: b1_seed_*.json, step1_awakening and step2_awakening of the dense_ufr_x cells; Suite A summary.json

Claim: The theory "shows that a smooth radial cap keeps the edit inside the span, bounds the downstream KL by the size of the edit, and predicts that Adam, unlike SGD, awakens the off-support weights of a dense port; all three hold in the experiments."

Evidence: Span: containment holds in the float32 recomputation. The edit that ran leaks 0.108 and 0.083 of its norm outside the span on Gemma-3 and 0.310 and 0.030 on Gemma-2 (Tables b2_g3 and b2_g2, bf16 rounding included). KL bound: no script estimates L_tail, so the bound was compared with nothing. Its dormant branch never occurs on Gemma-3: a_off_wiki_exact_zero_frac and a_off_unrel_exact_zero_frac are 0 on all five seeds, while the caption at l.185 claims "exact off-topic dormancy". Awakening: the threshold is 0.1 times the learning rate, so it is 0.0005 for Adam and 0.005 for SGD. The text does not say so (raised 2026-12-10). The Step-2 "cascade" is not a cascade from zero. In the compatible Adam cell, 35% (Gemma-3) and 53% (Gemma-2) of upstream off-support weights had already moved at Step 1. Output rows of untouched channels moved by a full 0.005 at Step 1 in 10 of 10 runs, so the premise of zero gradient on untouched channels failed every time. The mean displacement after Step 2 is 0.98 and 1.16 learning rates, not the predicted 0.744.

Fix: Say that containment is a design property that holds up to rounding, that the KL bound was not tested, and that Adam moves every weight with a nonzero gradient by about one learning rate. Give the thresholds, the Step-1 upstream fractions and the mean displacements for both optimizers.

What would show this finding wrong: A stored L_tail estimate compared with a measured KL, or step1_awakening.upstream_off_awaken_frac near 0 under Adam.

### P34-T-10. p3:thm:span part 3 is wrong as read, and part 2 is tight only for edits outside the span

Severity medium; raised earlier, still in text. Where: M34 l.221-222, proof l.1106-1108; P3 l.206-207. Data: outputs/paper3/p3_phase0_sanity/gemma3_1b_artifacts.pt and gemma2_2b_artifacts.pt

Claim: Confinement cuts "expected squared layer-l interference by d_model/K (144x on Gemma-3-1B; 288x on Gemma-2-2B)"; equality holds "uniquely at the tangent perturbation ... attained under Pi_R"

Evidence: For isotropic unit w and any fixed edit, E<w,dh>^2 = dh' E[ww'] dh = ||dh||^2/d. The span does not enter. Simulation at d = 1152, K = 8: 8.67e-4 for an in-span edit, 8.59e-4 for a generic edit of equal norm, 1/d = 8.68e-4. The factor d/K is correct only for the worst case over all edits in the span against the worst case over the whole ball. The corrected statement predicts the paper's own negative result: equal-size edits interfere equally, in or out of the span. Part 2: the theorem assumes dh = Pi(Dc), so dh lies in the span. The extremal vector has <h,dh> = -rho^2 ||h||^2 and norm rho ||h||. A vector of the span can meet both only if ||P_D h|| >= rho ||h|| (for rank at least 2). For the stored mean residual direction this ratio is 0.676 on Gemma-3, which is enough for rho = 0.038. On Gemma-2 it is 0.029, below rho = 0.0975, so the bound is not attained. There the sharp norm interval is [0.9996, 1.0076], not [0.9025, 1.0975]. The minimizer is unique only up to the free choice of the perpendicular unit vector.

Fix: Replace the d/K sentence by: at fixed norm the expected squared interference is ||dh||^2/d for every edit; confinement reduces only the worst case. Say that part 2 is sharp in R^d and is attained inside the span if and only if ||P_D h|| >= rho ||h||.

What would show this finding wrong: A fixed in-span edit whose mean squared projection on isotropic directions differs from ||dh||^2/d.

### P34-T-11. The numerical ledgers do not verify the claims they are attached to

Severity medium; raised earlier, still in text. Where: M34 l.283, 384, 1134, 1364-1383; P3 l.299, 637; P4 l.258, 611-632. Plan: Research/docs/research/2026-12-08-p4-plasticity-frontier/02_math_and_benchmark_plan.md l.18, 123, 165-174. Data: outputs/paper4/*/summary.json, suite_c2.n16_scaling_probe

Claim: "5/5 checks passing" and "4/4 passed with planted negative controls" for theorems of which three are false as stated

Evidence: (a) The scripts are in neither the repository nor the vault. The plan records "zero scratch scripts left in repositories". Only small analogues exist in tests/test_p4_plasticity.py. (b) The Step-20 KL cut of 2.400e7 against e^17 was obtained on a tail described as three SwiGLU layers. In my check a tail that reads only the current position gives 2.44e7. A tail that averages over earlier positions gives 3.2. The real tails have attention, so the check could not detect the error in the KL bound. (c) The routing row is a synthetic mixture. The registered N = 16 probe disagrees on every number (Gemma-3 / Gemma-2 against ledger): hybrid paraphrase recall 0.578 / 0.719 against 0.992, hybrid pair collision 0.186 / 0.164 against 0.014, hybrid near-miss triggers 0.100 / 0.112 against 0.000, tight GRACE recall 0.602 / 0.588 against 0.046, SAE-key collision 0.155 / 0.208 against 0.497. (d) The "tangent adversary exact to 1.11e-16" is usually not an admissible edit. At d = 256, K = 8, rho = 0.25 the extremal vector lies in the span for 4% of random draws. (e) The ledger omits that decay fails at gamma = 1.08.

Fix: Commit the scripts or drop the ledgers. Describe them as simulations of the assumed recursions and of synthetic data. Put the registered routing numbers beside the synthetic ones.

What would show this finding wrong: A committed script that reproduces the ledger on a tail with attention, or registered routing metrics close to the ledger values.

### P34-T-12. Most numbered theorem parts are compared with no measurement, and several can be cut

Severity medium; raised earlier, still in text. Where: M34 l.203-281, 333-382, 1022-1096; P3 l.186-297; P4 l.160-256

Claim: The abstracts of P3 and P4 present four proved theorems each as the theory behind the experiments

Evidence: I count 27 numbered parts. These touch a measurement: span(1), as a float32 leakage check; efe(1) and (2), as an eigenvalue check and the null-anchor separation; ufrx(1) to (4) in Suite B1, where parts 1 and 4 are contradicted; routing(2), where the trigger rate exceeds the design value; ufr(2), where the conduit fraction is 94.0% against 94.6%, a property of the masks that involves no language model; and ufr(3) in Suite C3. The constants L_tail, beta_M, gamma_AR, p_leak and cos(theta) are never measured on either model, so every inequality that contains them is untested. Identities or definitions: span(1), plasticity(3), the Pythagorean split, darkmatter(1), routing(3). The entrywise bound in plasticity(4) is 20 to 35 at m = 64 with the coherences in the plan (0.314 and 0.551), where Cauchy-Schwarz gives 1. The lemma is Lemma 2.2 of Boehning (1992, Ann. Inst. Stat. Math. 44, 197-200), A_p - pp' <= [E - 11'/(k+1)]/2, and no bibliography cites it.

Fix: Keep as theorems: the tail-KL bound, with Boehning cited for the lemma, and ufrx part 1 with its missing hypothesis. Keep as remarks: span(1) and (4), the EFE result, Adam's 0.744 step, the conduit probability, the exact zero for disjoint blocks. Cut: span(3), plasticity, darkmatter, the routing bounds, ufr(1) and the leak half of ufr(3).

What would show this finding wrong: A table or script that compares any of the cut inequalities with a measured quantity on Gemma.

### P34-T-13. Small errors in proofs and statements

Severity low; raised earlier, still in text. Where: M34 l.231, 374-379, 482, 1331; P3 l.216, 376; P4 l.248-253, 578

Claim: Proof of plasticity part 2: "gamma^{r/2} ((d-r)/(d-gamma r))^{(d-r)/2} <= exp(...)"; "exact probability q_out"; "SwiGLU layers"; "No WikiText-2 prompt reaches exact 0.0 KL"

Evidence: (a) The fraction is inverted. At r = 8, d = 1152, gamma = 4 the printed left side is 4.7e7 and the right side is 0.00157. With (d - gamma r)/(d - r) the left side is 0.00138 and the inequality holds, so the theorem stands. (b) 1-(1-p)^m is exact for independent edges. The masks have a fixed edge count, for which the conduit probability is 0.946186 and not 0.945904. Also 1-(5/6)^64 = 0.9999914, not 0.9999915. (c) Both Gemma config.json files give gelu_pytorch_tanh, so the gated MLP is GeGLU and not SwiGLU. (d) The sentence on exact zeros is true on Gemma-3. On Gemma-2 it is false: a_off_wiki_exact_zero_frac is 0.125 on seed 256 and 0.234 on seed 1024.

Fix: Invert the fraction. Write "for independent edges" and 0.9999914. Write GeGLU. Restrict the exact-zero sentence to Gemma-3-1B.

What would show this finding wrong: Evaluating the printed expression at r = 8, d = 1152, gamma = 4 and finding a value below 0.00157.

### P34-T. Checked and found correct

- Theorem and proof texts in M34 are identical to those in P3 and P4 apart from cross-references, so every line-level finding applies to both versions.
- p3:thm:span part 1 (containment, Gershgorin bound), the inequalities in part 2, and part 4 (cap Jacobian, 1-Lipschitz property, smoothness of gate and cap) are correct.
- p3:lem:fisher: I reconstructed every case of the proof. It is correct, and the numerical maximum over 20,000 draws is 0.5.
- p3:thm:tail_kl: the constants 1/4, 1/2 (Jeffreys) and 1/(2 sqrt 2) (total variation) are correct and sharp. The arctanh inversion and the wake-event bound are correct under the stated Lipschitz assumption.
- p3:thm:efe: all three parts are correct. The constant 3/2 in part 2 can be 1. The population-SD identity holds for V = 2, 3 and 5.
- p3:thm:ufrx parts 2 and 3: the Adam factor sqrt(1+beta_2)/(1+beta_1) = 0.7441 and the SGD orders are correct for zero-initialized moments, no weight decay and a gradient well above epsilon.
- p4:thm:plasticity: part 1, the Beta law and final tail bound in part 2, and parts 3 and 4 are correct. The exact tail at K = 8 is 8.2e-5 and 8.7e-5, below the quoted 0.00157.
- p4:thm:darkmatter part 1 and the geometric sum in part 3 are correct.
- p4:thm:routing: the union bound is correct when tau_i >= mu_off,i. The +7.4% growth in z, the soft-gate bound and the conditional zero-KL statement are correct.
- p4:thm:ufr: the O(rho^2) upper bound is correct, and the conduit probability 0.9459 is correct for independent edges.
- Ledger drift values 1.666, 1,435x, 3,556x and 126.3 are reproduced from the recursion taken as an equality.
- Suite C3 accuracies, forgetting KLs and sign-flip p values are reproduced from the per-seed files, except the 2/5 count.
- 

### P34-T. Not checked

- Whether any bound is informative on the real models. L_tail, beta_M, gamma_AR, p_leak and cos(theta; D_8) are not stored, and measuring them needs a language model run.
- Which term erases the untouched skills in Suite B1. The dormancy hinge is my best guess. No run with lambda_dorm = 0 exists.
- What a five-seed K=8 arm with the gain scaled to rho would reach. The evidence that it would exceed the base is one diagnostic seed.
- Whether the slot-gate leak in Suite C3 is a constant share of each batch or intermittent. The Adam step size on leaked weights depends on it.
- Whether "SAE dark matter" as used here (the complement of at most 256 recruited atoms) matches the definition of Engels et al. I suspect it does not, but I did not read that paper for this review.
- The rank of the full SAE decoders and the coherence values quoted from the plan.
- The origin of the off-topic trigger rates above alpha: heavy tails of the scores or a shift between calibration and test text.
- The figures of the three manuscripts and the related-work sections.
- The mathematics of P1 and P2. The 38 dB PSNR cutoff belongs to P1 and lies outside this scope.

## C. Consistency across the five manuscripts

M34 carries over every P3 and P4 table without changing a number, but its newly written abstract, introduction, discussion and conclusion misstate those tables. Three of the new claims fail against the paper's own data: that no result separates block structure from random sparsity, that confinement works mainly by limiting what an edit can learn, and that the two series use different splits. Suite C1 is the same six-task stream as Suite B2, so its weaker LoRA, O-LoRA and LoReFT numbers come from less training. Against the Suite B2 O-LoRA, the Gemma-3 accuracy lead is no longer consistent across seeds. Across the set, only P1 discloses the faulty memory, P2 headlines a forgetting claim that P1 withdrew for want of a control, and P4 still quotes P3 values that P3 replaced. On the 38 dB cutoff: it does exclude some Paper 2 networks, but the Paper 2 language-model results keep their direction with or without the parity filter. M34 needs a major revision, and P3 and P4 should be retired once it is corrected.

Recommendation: major revision.

### C-1. M34 denies a topology effect that its own Suite C3 reports

Severity critical; new. Where: M34 lines 88 (abstract), 98, 925, 933 against lines 887 and 889; llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b/runs/c3_seed_*.json and p4_gemma2_2b/runs/c3_seed_*.json, keys arms.shared_ufr_* and arms.shared_randsparse_*

Claim: Line 98: "nothing in either series shows that evolved or block-structured topology does better than random sparsity of the same density". Line 933: "no comparison separates evolved structure from random sparsity of the same density".

Evidence: I recomputed retained accuracy (final_avg_top1_t1_t6) per seed for the block mask against the random mask of equal density. Adam: +6.04 points on Gemma-3 (0.214 vs 0.154, 5/5, paired-t [+3.7, +8.4]) and +2.97 on Gemma-2 (0.347 vs 0.317, 5/5, [+1.4, +4.5]). Momentum-SGD: +6.20 on Gemma-2 (0.347 vs 0.285, 5/5, [+3.5, +8.9]) and +2.16 on Gemma-3 (4/5, interval includes zero). On Gemma-2 the block mask also has lower forgetting KL on 5/5 seeds under both optimizers (0.608 vs 0.754; 0.399 vs 0.610). Lines 887 and 889 print these results. The abstract's exception names Adam only and calls the lead small. Line 925 reports the leads, then says they give no reason to credit structure "rather than sparsity itself", although the control has the same sparsity. One result goes the other way: under Adam on Gemma-3 the random mask has lower forgetting KL on 5/5 seeds (3.58 vs 5.21). The block mask is set by hand (line 367). Evolved topology was tested only in the fixed span, where line 403 says the random control was not matched at T0.

Fix: State that block-structured sharing keeps 3.0 to 6.2 points more accuracy than an equal-density random mask on every seed in three of four model and optimizer cells, below the registered 8 points, with mixed forgetting KL on Gemma-3. Say separately that evolved topology has no valid random control yet. Change lines 88, 98, 925 and 933.

What would show this finding wrong: Per-seed Suite C3 files in which the random mask matches the block mask on retained accuracy in those three cells.

### C-2. The stated reason why confinement keeps collateral low is contradicted by the paper's own control

Severity critical; new. Where: M34 lines 88, 98, 923, 933 against Table p4:tab:c1_main lines 678-682 and 694-698; outputs/paper4/p4_*/runs/c1_seed_*.json, arms dyn_sae_m64, dyn_sae_m256, kv_free_r4_l17 and kv_free_r4_l20

Claim: Line 88: "It shows that confinement keeps off-topic collateral low mainly by limiting what an edit can learn." Line 923: "The selectivity of the span is, therefore, mostly the smallness of the edit."

Evidence: Suite C1 keeps the trigger gate fixed and changes only where the edit may write (line 289). I compared the m=64 span with the unconfined rank-4 edit per seed. The confined edit has higher current-task accuracy (0.374 vs 0.355, 5/5, Gemma-3; 0.402 vs 0.391, 4/5, Gemma-2). It also has lower KL on the base skills (t0_final_forget_kl 0.155 vs 0.746 and 0.126 vs 0.672, 5/5 on both) and lower WikiText KL (0.0021 vs 0.0034, 4/5; 0.0047 vs 0.0082, 5/5). So confinement lowered collateral while the edit learned more. At m=256 the WikiText KL is not lower (0.0039 vs 0.0034; 0.0161 vs 0.0082, higher on 5/5 on Gemma-2). Both gated arms sit far below O-LoRA (0.181 and 0.234), so most of the WikiText reduction comes from the gate. The stated reason fits the eight-atom series only, and neither P3 nor P4 makes the general claim.

Fix: Limit the sentence to the eight-atom graft. Add the Suite C1 answer to the abstract and line 923: with the gate held fixed, an m=64 span cuts base-skill KL about five times at equal or better accuracy, and the gate accounts for most of the WikiText reduction.

What would show this finding wrong: Per-seed values in which the m=64 span learns less than the rank-4 unconfined edit, or has equal or higher base-skill KL.

### C-3. The two series share the same splits; the Suite C1 baselines are weaker because they were trained less

Severity high; new. Where: M34 line 391, also 417 and 923; src/llm_efe_picbreeder/plasticity/stress_tasks_p4.py:1287-1296; grafting/benchmark_suites.py:1462; configs/p3_*_full.yaml (suite_b2) and configs/p4_*.yaml (suite_c1)

Claim: "They differ in their splits: the fixed-span series evaluates on the splits of its own protocol, while the task-adaptive series enforces zero prompt and continuation overlap between train and test, which lowers every method's accuracy."

Evidence: build_suite_c1_stream returns build_suite_b2_stream(suite_a), described in the code as the "exact Paper 3 Suite B2 6-task stream". The split file has not changed since 2026-12-08, before both reruns. Stored base accuracy per task agrees on both models to within one test token on T4 and T5, and the eight seed-42 generation prompts on Gemma-3 are identical. The same baselines still score differently. Retained top-1, B2 then C1 (Gemma-3; Gemma-2): LoReFT 0.335, 0.221; 0.337, 0.200. LoRA 0.344, 0.253; 0.355, 0.169. O-LoRA 0.359, 0.341; 0.357, 0.294. LoRA's current accuracy on Gemma-3 is not lower at all (0.380 at line 568, 0.385 at line 687). The training differs. B2 gives a 120-step T0 warm start, 50 steps per task at batch 16, and a learning rate chosen from three per task on validation. C1 uses one fixed rate and 35 steps at batch 12 (24 at batch 8 on Gemma-2). Against the B2 O-LoRA, the m=64 lead on Gemma-3 falls from +3.36 points (5/5) to +1.48 (3/5, p=0.375). The m=256 lead on Gemma-2 falls from +12.0 to +5.7 (still 5/5). The forgetting ratios fall from 27 and 29 to 20 and 14. This is indicative rather than matched, because B2 trains T0 and uses an FP32 output head. M34 also does not say that train and test share the same two sentence frames (_expand_split_disjoint_rows).

Fix: Delete the sentence. Say that both series use the same six tasks, with disjoint prompts and continuations but shared sentence frames, and that the baselines differ in training. Retrain the C1 baselines with the B2 tuning, or print both sets and both ratios.

What would show this finding wrong: A comparison of the two suites' test prompts that shows different items.

### C-4. The headline 27 to 29 times lower forgetting KL is mostly drift on skills that were never edited

Severity high; raised earlier, still in text. Where: M34 lines 88, 671, 678, 695, 717, 923; P4:80; outputs/paper4/p4_*/summary.json key forget_kl_column_definitions; c1_seed_*.json

Claim: "at 27 to 29 times lower forgetting KL than O-LoRA"

Evidence: The stored definition says T0 "is the Suite A base-skill set (not an edited task), so this column mixes base-skill collateral and prior-edit forgetting". I recomputed the parts. T0 supplies 91% of the graft's value on Gemma-3 (m=64) and 99.7% on Gemma-2 (m=256). Split up, the graft is 7.9 and 6.7 times below O-LoRA on the unedited base skills. On the edited tasks T1-T5 it is 225 and about 7,100 times below, where earlier modules are frozen and gated. M34 never says that T0 is unedited in Suite C1; the only mention there is the column header at line 671. In Suite B2 the same "T0-T5" label refers to a trained T0 (line 544), so the two tables report different quantities, and line 923 quotes ratios from both. This was point M4 of docs/peer-review_2026-12-09.md, line 207.

Fix: Print base-skill KL and T1-T5 KL as two columns, quote both ratios in the abstract, and state in the protocol that T0 is trained in Suite B2 and untouched in Suite C1.

What would show this finding wrong: A training step on T0 in the Suite C1 runner.

### C-5. "Original criteria" and "without post-hoc revision" are contradicted by the stored deviation list

Severity high; raised earlier, still in text. Where: M34 lines 887, 889, 896, 901, 916, 954, 983; P3:84, 97, 553, 558; P4:80, 91, 512, 517; outputs/paper4/p4_*/summary.json key deviations_from_registered_plan; Research/docs/research/2026-12-08-p4-plasticity-frontier/00_MASTER_PLAN.md lines 148-152

Claim: Line 896: "Every verdict is reported against the original criteria." Line 983: "evaluated strictly against pre-run thresholds without post-hoc revision".

Evidence: Both P4 summaries list nine deviations. D3, D4, D5 and D7 are marked post_hoc true and dated 2026-12-09; D1 and D2 are marked more lenient. D5 changes a reported outcome. Plan line 151 registers the third P4-H4 criterion as overlap above 85% for the random mask against below 15% for the "clean-gate UFR". The clean-gate values are 95.5% and 0.0%, so it passes on both models. The scorer used live-gate overlap instead (0.400 and 0.333), and line 887 calls that "failing the pre-registered <0.15 threshold". Line 916 and P4:80 then say no pass criterion is met on Gemma-2; against the plan, one of three is met. The partial verdict does not change. Line 896 also gives three hypotheses a 70% accuracy target, but the plan has 70% for H1, 68% for H3 and none for H5. For P3, the decision record says departures are stated "so the manuscript can disclose it", yet the headline dormancy cell (item 10, "Not specified by the plan") and the floor at p3_suite_b_protocol.py:906 ("Not in the registered plan") are not disclosed.

Fix: Add a short table of deviations with dates and directions for both series. Replace the "original criteria" and "without post-hoc" phrases. Report P4-H4 criterion 3 as passed as registered and failed under the stricter live-gate measure.

What would show this finding wrong: A version of the plan dated before the first runs that registers the live-gate overlap.

### C-6. Only Paper 1 discloses the faulty memory, and P3 and M34 give a cause that was ruled out

Severity high; raised earlier, still in text. Where: P1:93, 261, 887; P2:84, 97; P3:97, 312, 643; P4:91; M34:403, 1140; docs/cpu-nondeterminism_2026-12-09.md lines 3 and 74-90

Claim: M34:1140: "a rare transient single-row lm_head logit corruption in the Windows PyTorch oneDNN BF16 path (about one in 55 evaluation calls)"

Evidence: The repository note says "The mismatches are not caused by BF16 precision: they occur in FP32". Memtest86+ found nine errors in one pass at the overclock profile. After the memory returned to its default speed, 0 of 119 repeated passes differed. P1:261 reports this. A search of P2, P3, P4 and M34 for Memtest, faulty memory, overclock and nondeterminism finds nothing except the BF16 sentence in P3 and M34. Those papers say the rerun differs from "an earlier campaign", in P3 and M34 even in direction, but give no hardware reason. M34 also drops P4:91's statement that the task-adaptive series had its own earlier five-seed campaign; line 403 admits one for the fixed-span series only. The stored reruns I opened date from 2026-12-11 and 12, after the repair, so this is a disclosure error and not evidence against the rerun numbers.

Fix: Put the P1:261 paragraph in the methods of P2 and M34. Replace the oneDNN explanation with the memory fault. State that both M34 series had earlier campaigns on the faulty memory.

What would show this finding wrong: A repeat-pass test that still shows mismatches at the default memory speed.

### C-7. Paper 2 headlines a forgetting advantage that Paper 1 withdrew for want of a sparse-topology control

Severity high; follows from an established item. Where: P2:84, 374, 652, 660 against P1:488, P2:91 and M34:925

Claim: P2:84: evolved circuits "lower Adam forgetting 2.29x-3.82x below Dense SGD Twins and 2.13x-4.82x below Dense UFR+X (5/5)"

Evidence: P1:488 made the same kind of claim, for updates restricted to the evolved sparse graph, and now says: "That comparison needs a twin with the evolved sparse topology, the same control that separates search from sparsity ... We withdraw the claim." P2 Track 1 compares the evolved network with dense and ReLU twins and with its own dense port. Its stored arms are cascading, flat and fixed-goal evolution, with no random-sparse or sparse-topology twin. P2:91 itself says the visual study found "no forgetting advantage" and that the signature "appears to belong to the sparse graph rather than to the search". M34:925 reports that a random mask of matched sparsity forgets no more than the evolved graft. The evolved networks also learn less of the edit (established item P2-b), so lower forgetting is what fewer trainable weights would give.

Fix: Add a random-sparse or sparse-topology twin to Track 1. Until then, move the claim out of the abstract and scorecard and say it cannot be separated from sparsity or from learning less.

What would show this finding wrong: A stored Track 1 random-sparse control that forgets more than the evolved network at matched edit error.

### C-8. Paper 4 still quotes Paper 3 values that Paper 3 replaced; P3 and P4 should be retired in favor of M34

Severity high; raised earlier, still in text. Where: P4:80, 87, 89 against P3:84, 99, 547 and P4:292, 308; titles at P4:71 and M34:75

Claim: P4:80: the companion study "capped current-task accuracy near ungrafted base performance (25.3%-26.1%)". P4:87: "37-51 parameter" grafts and forgetting "681x-3,672x below continual PEFT".

Evidence: P3 now reports 22.1% to 24.5% for bounded adapters against bases of 22.3% and 23.8%, 69 to 80 active parameters on average, and 736 to 2,900 times. P4's own table has 22.4% and 23.8% with 68.8 and 79.8 parameters for the same graft. M34 reproduces every P3 and P4 table, so keeping all three leaves two versions of each result. The messages also conflict: P4 is titled "Breaking the Plasticity-Collateral Frontier", while the hypothesis of that name (P4-H1) failed on both models and M34 is titled "A Registered Negative Result". PUBLICATION_ROADMAP.md already recommends one merged paper.

Fix: Retire P3 and P4 once M34 is corrected, and remove the dennis2026graft entry from anything that remains. If P4 is kept, replace the four stale values and the title.

What would show this finding wrong: A current P3 table that shows 25.3% to 26.1% or 37 to 51 parameters.

### C-9. M34 computes repetition and collapse by two different rules under the same labels

Severity medium; new. Where: M34:622, 632, 639-641 against 744-756 and 770; scripts/run_p3_suite_b_gemma2.py:3471-3492; grafting/benchmark_suites.py compute_me_ppl_and_repetition; plasticity/p4_runner_core.py:4575-4584

Claim: Gemma-2-2B O-LoRA has a collapse flag of 65.0% (line 641) and a "Col." of 0.0% (line 755).

Evidence: The first table flags a completion if its perplexity exceeds 1000, its trigram repetition exceeds 0.30, or it is shorter than eight characters. The second flags perplexity only, and M34 never defines "Col.". I rescored the stored Suite C1 completions with the first rule: O-LoRA 80% and 85%, LoRA 80% and 95%, unedited base 27.5% and 20% (Gemma-3, Gemma-2). Repetition differs too. The unedited Gemma-3 base is 0.171 at line 632 and 0.198 at line 746 with the same auditor perplexities, because one table counts trigrams in prompt plus completion and the other in the completion only. This affects a registered criterion: the P4-H2 cure requires 0.0% collapse (plan line 149). It holds on 4/5 and 5/5 seeds under the perplexity rule, but on 1/5 and 3/5 under the rule printed at line 622. The unedited base also fails that stricter rule, so zero collapse is not a fair bar under it. P4's fluency pass rule (stored as blind_fluency_pass_rule) is not stated in P4 or M34.

Fix: Use one rule for both tables, define every column, state the fluency pass rule, and say which collapse rule scored P4-H2.

What would show this finding wrong: Code showing that both tables use the same collapse and repetition functions on the same text.

### C-10. The parity rule is "or" in Paper 2 and "and" in Paper 1, and Paper 2's headline uses no parity filter (38 dB question)

Severity medium; raised earlier, still in text. Where: P2:84, 298, 349, 374 against P1:267; scripts/run_phase1_track1_ufr.py:254-260 and 821; diagnostics/stage2_controls.py:37-60; outputs/paper2/phase1_track1/summary.json and phase1_track1_10seed/summary.json, key stage2_controls.port_parity

Claim: P2:298: twins are trained "strictly to behavioral parity (R^2 >= 0.99 or PSNR >= 38 dB)". P1:267 requires R^2 >= 0.99 and at least 38 dB.

Evidence: P2's code has both rules: "or" on the means in the gate (line 821) and "and" per port in the stored filter. P2:374 describes that filter as dropping ports that miss R^2 >= 0.99; it also requires 38 dB, from both twins. The headline values use all 30 ports, but only 23, 20 and 17 of 30 have both twins at parity, and the Gemma-2 twin called "matching" has mean R^2 0.9609. The 38 dB clause is not idle here. At ten seeds R^2 alone admits 53, 46 and 37 of 60 ports; with 38 dB it is 51, 40 and 32, and with 40 dB 43, 35 and 25. The language-model results do not depend on the filter for their direction. Novel-map ratios are 3.23 and 5.38 unfiltered, and 5.25 and 5.51 filtered. At ten seeds the filtered forgetting difference excludes zero on both teachers (9/9, [-0.0123, -0.0032]; 10/10, [-0.0116, -0.0008]), which P2 omits. The torus does depend on it: its forgetting ratio falls from 9.0 to 1.9 at five seeds and from 7.4 to 1.5 (4/8) at ten.

Fix: Write "and" in both papers, correct the filter description, make the filtered ten-seed values primary in P2, and add a small table of admitted counts at several PSNR cutoffs.

What would show this finding wrong: A recount of port_parity that gives different admitted counts.

### C-11. The discussion compares the grafts' retained accuracy with the baselines' current-task accuracy

Severity medium; new. Where: M34:923 against Table p4:tab:c1_main lines 683-687 and 699-703; P4:80, 91, 551

Claim: "Task-adaptive grafts retain 37.4% (Gemma-3-1B, m=64) and 41.4% (Gemma-2-2B, m=256) six-task accuracy, which is the level every continual method reaches on disjoint splits"

Evidence: No baseline retains that level on both models. Final top-1 on Gemma-3 and Gemma-2 is O-LoRA 0.341 and 0.294, LoRA 0.253 and 0.169, LoReFT 0.221 and 0.200, WISE 0.242 and 0.349, GRACE 0.345 and 0.386. The 38 to 41% range is the current-task accuracy of LoRA, O-LoRA and LoReFT. P4:551 gives both ranges correctly, and M34 lost the distinction and with it the main positive result. Even for current-task accuracy "every" is wrong, there and at P4:80 and 91: WISE has 0.312 and 0.367, and GRACE has 0.344 on Gemma-3.

Fix: Write that the grafts retain 37.4% and 41.4%, against 17 to 34% for LoRA, O-LoRA and LoReFT and 24 to 39% for WISE and GRACE, with the training caveat from the splits finding.

What would show this finding wrong: A Suite C1 table in which the baselines' final top-1 reaches 37 to 41% on both models.

### C-12. "The one mechanism that holds without qualification" is only a partial result, and confined edits show it too

Severity medium; new. Where: M34:98 and 927 against 289, 679, 722, 746-750, 770, 914; outputs/paper4/p4_gemma3_1b/summary.json key hypotheses.P4-H2.metrics.sae_vs_kv_persist_rep3

Claim: "The one mechanism that holds without qualification concerns edits that are not confined at all: they overfit, they loop, and a decay applied over the target window removes most of the looping."

Evidence: The hypothesis that tests this, P4-H2, is Partial on both models (line 914), and its cure criterion is met on 4/5 seeds on Gemma-3. The confined m=256 edit also overfits on Gemma-3 (lift -0.558, line 679). It repeats more than the unedited model on both (0.306 vs 0.198; 0.295 vs 0.180), and decay lowers that too (0.148 and 0.132). On Gemma-3 the difference in repetition between confined and unconfined edits is 4/5 seeds with two-sided p 0.125 and a stored paired-t interval of [-0.249, +0.052]. The decay is also misdescribed: its factor is 1 throughout the target window (s up to 3) and falls only after it (lines 289 and 722).

Fix: Drop "without qualification". Say that both confined m=256 and unconfined edits repeat more than the base, unconfined ones more so on average, and that decay after the target window lowers repetition in both.

What would show this finding wrong: A Pass verdict for P4-H2, or m=256 repetition at the base level.

### C-13. Interval type, test sidedness and multiplicity policy differ between papers and between the two halves of M34

Severity medium; raised earlier, still in text. Where: P1:265; P2:97, 663; P3:309; P4:271; M34:391, 400, 417, 770

Claim: M34:391: "exact two-sided sign-flip tests". M34:417: "every CI quoted in the main text" is a 10,000-resample bootstrap interval.

Evidence: P1:265 withdraws percentile bootstrap intervals, uses two-sided p below 0.05, and says "no five-seed comparison can pass this bar". P2 uses paired-t intervals and reports that every Holm-adjusted p is 1.0 at five seeds. M34's fixed-span half uses paired-t intervals (line 400) and its task-adaptive half uses the bootstrap (line 417). M34 prints one-sided p values 28 times and two-sided 14 times, despite line 391. P3, P4 and M34 contain no multiplicity statement. The choice changes a reading: for confined against unconfined repetition on Gemma-3, line 770 prints a bootstrap interval of [-0.206, -0.013], while the stored paired-t interval is [-0.249, +0.052].

Fix: Adopt the P1 policy everywhere: two-sided p, paired-t intervals, one sentence on the 0.0625 floor at five seeds, and one on multiplicity. The paired-t intervals for the registered comparisons are already stored.

What would show this finding wrong: A multiplicity statement in P3, P4 or M34, or one interval type throughout M34.

### C-14. Leftover labels, undefined terms and conflicting descriptions

Severity low; new. Where: M34:51, 164, 314, 367, 403, 582, 665, 675, 691, 744, 853, 864, 1152, 1364-1382, 1427; P2:663; P1:84, 269; diagnostics/ufr_suite.py:870; grafting/sae_span_graft.py:644-651

Claim: M34:675: "Paper 3 UFR (K=8)", in a paper that defines no Paper 3.

Evidence: "Paper 3" remains at lines 675, 691, 853, 864 and 1427. The PDF title (51) is still P3's. Caption 1152 calls the fixed-span pre-flight checks "live checks of the task-adaptive theorems". Table p4:tab:num_verify numbers its theorems 1 to 4, but the compiled numbers are 7, 4, 8 and 5, so lines 1364 and 1369 read "Theorems 7-5". The figure at 314 says "BF16 2-pass consensus guard", while 417 says single-pass. Line 403 refers to a "previous version of this manuscript" and to "five verdicts" in a ten-hypothesis paper. EFE and EoT are used from line 164 and never expanded. Base Integrity-32 for Gemma-2 is 0.750 at 582 and 0.688 at 665, unexplained. UFR means a measured property in P1:84 but a hand-set block-diagonal mask in M34:367. "Awakening" uses a threshold of 0.5 lr in P2's code and 0.1 lr in P3's, and no text gives either. P2:663 says "6-core CPU workstation", while P1:269 says 12-core and M34:396 names a Ryzen 9 9900X.

Fix: Rename the rows "fixed-span graft", fix the PDF title, captions, theorem numbers and guard label, expand the acronyms, call the Suite C3 arm "block-masked", state the awakening thresholds, and correct the P2 hardware line.

What would show this finding wrong: The listed lines reading differently in the current files.

### C. Checked and found correct

- M34 table rows: a line-by-line comparison with P3 and P4 (labels normalized) finds no altered data row; the new text is confined to the abstract, introduction, protocol bridge, discussion, verdict table and conclusion.
- The numbers in M34 lines 896-930 and Table tab:verdicts match the source scorecards; the errors are in the sentences built on them.
- Suite C1 and Suite C3 means for the arms I used, and the Suite B2 means for LoReFT, LoRA, O-LoRA and the sparse graft, reproduce from the per-seed files.
- The P2 Track 1 ratios 3.23, 5.38, 2.29, 3.82, 2.13 and 4.82 reproduce from outputs/paper2/phase1_track1/summary.json.
- Stored leakage audits report zero prompt and continuation overlap for both Suite B2 and Suite C1.
- What P2, P3, P4 and M34 now say about Paper 1's reuse result agrees with Paper 1; the narrative items of the 2026-12-17 consistency report are fixed.
- The bibliography entries dennis2026visual, dennis2026llm and dennis2026graft carry the current titles in every paper that cites them.
- The five shared seeds (42, 137, 256, 512, 1024) agree across all papers.
- KoLeo uses the same formula, float64 and epsilon 1e-6 in both code packages, and the revisit rate uses cosine above 0.95 with a ten-generation gap in P1's ablations and in P2.
- The P4-H4 (partial) and P4-H5 (fail) verdicts stand under the registered plan, even though the reported count of met P4-H4 criteria does not.
- The four-pass memory test at default speed is recorded as clean, and the stored reruns I opened date from after the memory was corrected.

### C. Not checked

- Whether Suite C1 baselines retrained with the Suite B2 tuning would close the accuracy gap; this needs new runs.
- Paper 2 effects under R^2 alone without the 38 dB clause; per-port effects are not stored, only counts and seed means.
- Paper 1's own 38 dB sensitivity (established item P1-d); I did not redo it.
- Sentence frames of tasks T3 to T6; I read the shared helper and tasks T1 and T2 only.
- Commit identifiers for the Gemma-2 Suite B2 runs and for the Suite C1 runs are not stored in readable form; that they used the same split file rests on the git history and on matching base accuracies.
- Paper 2 Tracks 2A, 2B and 3 beyond their cross-paper statements, including P2:524 on the undetermined cause of drift, which PUBLICATION_ROADMAP.md item 2.2 says was diagnosed.
- Why the residual norms differ between the two halves of M34 (16,039.9 and 359.9 against 15,773.1 and 345.7).
- Whether the tail-Lipschitz constant in the KL bound was ever measured, which M34:133 implies when it says the bound holds in the experiments.
- Proofs in the appendices, and the compiled PDF beyond the theorem numbers in main.aux.

## F. Framing, falsifiability and registration

By paper: P1 needs major revision, P2 should be rejected in its present form, M34 needs major revision, and P3 and P4 should be withdrawn in favor of M34. What stands is mostly negative: all five fixed-span hypotheses are refuted, gated per-task storage forgets little, the closed-form selector beats the neural ensembles and pixel surprisal, and random sparse graphs differ from gradient-trained twins as much as evolved ones do. The positive claims about evolved or unified factored structure do not stand. Paper 2's forgetting advantage disappears in its own unreported matched-adaptation control, its Fixed-Goal control is not separated from the EFE search, and Paper 1's proxies fail on the three human-bred genomes. The registration language is inaccurate, because scored statistics, budgets, one kill clause and a preflight gate changed after the first five-seed campaigns and few of these changes are disclosed; M34's abstract also misstates two of its main comparisons. The 38 dB cutoff has no stated basis: it does not drive Paper 1's printed novel-map result, but it alone rejects two of the three human-bred genomes in the 21 December forgetting run, so I would replace it with an R² bar.

Recommendation: major revision.

### F-1. Paper 2's own matched-adaptation control removes the forgetting advantage, and the paper does not report the control

Severity critical; new. Where: P2 lines 84, 374, 376, 652, 660, 663. Data: llm_efe_picbreeder/outputs/paper2/phase1_track1_10seed/summary.json, key teachers/<teacher>/stage2_controls/matched_adaptation/conditions/compat_concept_adam/comparison/levels/<level>/interference_per_seed

Claim: Abstract: 'lower Adam forgetting 2.29x-3.82x below Dense SGD Twins and 2.13x-4.82x below Dense UFR+X (5/5)'. Conclusion: 'yields sparse students with lower continual-edit interference than dense twins on most seeds and teachers'.

Evidence: The control compares forgetting after each network has removed the same fraction of the edit error. I recomputed it from the per-seed values with exact two-sided sign-flip p. The ratio is SGD twin over EFE sparse graph. Gemma-3-1B: 1.03 at level 0.25 (EFE lower on 5/9 seeds, p=0.77), 0.96 at 0.29 (4/9, p=0.64), 1.21 at 0.50 (4/9, p=0.46), 1.05 at 0.75 (4/8, p=0.70). Gemma-2-2B: 0.87 at 0.25 (4/10, p=0.16), 0.81 at 0.37 (4/10, p=0.26), 0.94 at 0.50 (6/10, p=0.69), 0.92 at 0.75 (4/9, p=0.70). Against Dense UFR+X the smallest p is 0.066. Of the 24 comparisons with the three dense twins, one is below 0.05 before correction (ReLU twin, Gemma-2-2B, level 0.25, p=0.006), and the smallest stored Holm p is 0.26. At matched edits the Fixed-Goal graphs forget about half as much as the EFE graphs on Gemma-3-1B (ratios 0.51 to 0.55; 0/7 for EFE and p=0.016 at level 0.75). The fixed-step ratios 2.35 and 3.54 that line 376 quotes come from the same file. The cause is the one already established: the evolved networks leave more of the edit undone. The decision record (docs/stage2-decisions_2026-12-09.md line 44) orders this run 'with the matched-adaptation control', and docs/audit-verification_2026-12-15.md line 350 notes that the manuscript does not report it. Neither note says what the control shows.

Fix: Print the matched-adaptation table beside the fixed-step table. Delete the forgetting claim from the abstract, scorecard, synthesis and conclusion, or restate it as 'forgets less at a fixed number of steps because it learns less'. Run the same control on Track 3 before keeping any Track 3 ratio.

What would show this finding wrong: A recomputation of interference_per_seed in which the EFE graphs forget less than the SGD twin on at least 8 of 10 seeds at some matched level on either teacher.

### F-2. Paper 2 calls its outcomes mixed, but a registered refutation clause is met for H1, H2, H3 and H4, and its lead result is scored on gates that were not registered

Severity critical; raised earlier, still in text. Where: P2 lines 84, 97, 374, 376, 425, 642-653. Plan: vault: docs/research/2026-12-06-llm-latent-picbreeder/00_MASTER_RESEARCH_PLAN.md lines 127, 317-321. Code: llm_efe_picbreeder/scripts/run_phase1_track1_ufr.py lines 812-830

Claim: 'The outcomes are mixed. Track 1 ... reaches a conditional go at five seeds'. Table tab:scorecard: 'refutations under our pre-registered kill criteria'.

Evidence: H1 is refuted if Frozen fails to beat Raw on eRank and KoLeo on at least 4/5 seeds; the stored counts are 0/5 and 1/5. H2 is refuted if EoT cuts the false-positive rate by less than 2x; it is 0.79x, and the phase3_sae_eot report (line 131) prints 'FAIL (KILL CRITERION)'. H3 is refuted if Cascading fails to beat Flat on Top-8 on at least 4/5 seeds or if retention is below 85%; it is 1/5 and 65% at 1,200 evaluations and 3/5 at 3,600. H4 is refuted if Fixed-Goal evolution matches UFR; that clause fires on Gemma-3-1B at ten seeds. The paper says a clause fires for H1 (lines 425, 649) and for H4 at ten seeds (line 376). It does not say so for H2 or H3, and no status cell says 'refuted'. The five-seed 'conditional go' uses a gate list without the registered Fixed-Goal, jitter and Fact(r) clauses. PUBLICATION_ROADMAP.md item 2.5 records that the five-seed run is PARTIAL under the registered rule and that the ten-seed registered gates are to be primary; the abstract leads with the other rule. H3 was registered at 17,760 evaluations per run, and H5 on Llama-3.2-1B or Qwen2.5-1.5B probes. The paper ran 1,200 and 3,600 evaluations and used Pythia-160M and GPT-2, and mentions neither departure. The H3 row also lists a Track 1 result as support, while H3 was registered for Track 2. The Track 3 ratios in the abstract are superseded (established item P2-a). The abstract has 487 words and 93 numerals, and a reader cannot learn from it that no registered hypothesis was confirmed. Parts of this were raised on 2026-12-09 (line 319) and 2026-12-10 (N2, N7); the text was changed only for H1 and for the ten-seed H4 run.

Fix: Open the abstract with the registered verdicts: H1, H2 and H3 refuted, H4 refuted on Gemma-3-1B and not confirmed on Gemma-2-2B, H5 not confirmed. Score Track 1 at ten seeds under the registered rule and move the legacy gates to an appendix. Add a list of departures from the plan: budget, transfer models, metrics and gates.

What would show this finding wrong: A plan version dated before the first Phase 1 results (2026-12-06 16:25) that contains the legacy gates, the smaller budgets or the substituted models, or stored values that satisfy the H2 and H3 clauses.

### F-3. Paper 2's title credits its search with a property that its Fixed-Goal control shows equally, and Table 1 leaves the control's values out

Severity critical; raised earlier, still in text. Where: P2 line 75 (title), 84, Table tab:track1 (lines 340-372), 376, 663. Data: outputs/paper2/phase1_track1_10seed/summary.json, stage2_controls/seed_metric_values. Same label in P4 line 71 (title) and in arm names of P3, P4 and M34

Claim: Title: 'Evolving Unified Factored Representations Inside Frozen Language Model Concept Spaces'. Abstract: 'an Active Inference framework'.

Evidence: Fixed-Goal evolution has no novelty score. Ten seeds, parity-filtered where the pipeline filters, EFE against Fixed-Goal. Gemma-3-1B: novel-map fraction 0.163 and 0.206 (EFE lower on 5/8, p=0.23), PCA symmetry energy 0.315 and 0.283 (6/10, p=0.66), forgetting 0.0034 and 0.0053 (5/8, p=0.33). Gemma-2-2B: 0.196 and 0.325 (5/6, p=0.16), 0.345 and 0.227 (EFE lower on only 2/10, p=0.066), 0.0020 and 0.0026 (4/6, p=0.63). Every search arm, Flat and Fixed-Goal included, differs from its own SGD twins by a factor of 2.0 to 6.0 on novel maps and symmetry energy. So the difference from twins is real and the search rule is not shown to matter. Table 1 prints Fixed-Goal for Fact(r) only, and line 376 gives two of the numbers above, both for Gemma-3-1B. No random sparse network was run in this setting, although Paper 1 (line 502) finds that such networks show the difference at least as strongly. The paper's last sentence says that the registered gates confirm the FER to UFR hypothesis in neither run, which contradicts the title. In P3, P4 and M34 'UFR' names arms without any test of the property; the 'block-structured UFR' of Suite C3 is a hand-drawn block mask.

Fix: Print the Fixed-Goal and Flat rows for every metric at ten seeds, add a size-matched random sparse arm, and take 'Unified Factored Representations' out of the title. Name arms by construction: evolved sparse graph, block mask, random mask, dense port.

What would show this finding wrong: A ten-seed comparison in which EFE graphs beat both Fixed-Goal and size-matched random sparse graphs on a measure that also separates the three Picbreeder genomes from random rewirings of their parts.

### F-4. 'Without post-hoc revision', 'unrevised' and 'fixed before the runs' are not accurate for P3, P4 and M34; the code and the decision record list the changes

Severity high; new. Where: P3 lines 84, 97, 312, 387; P4 lines 91, 511, 517 and Table tab:preflight; M34 lines 75 (title), 88, 391, 403, 911-912, 954, 983. Records: outputs/paper4/p4_gemma3_1b/summary.json key deviations_from_registered_plan; docs/stage2-decisions_2026-12-09.md lines 1-24 and 46-50; outputs/paper3/p3_suite_b_gemma3_1b/summary.json hypotheses/P3-H4/protocol/cells/*/matched_ce_drop

Claim: M34 and P4 captions: 'Verbatim pre-registered hypothesis scorecard ... evaluated strictly against pre-run thresholds without post-hoc revision'. P3: 'reported verbatim without post-hoc threshold adjustment'. M34 title: 'A Registered Negative Result'.

Evidence: Paper 4. The stored summary lists nine departures of the scorer from the plan. D3, D4, D5 and D7 carry post_hoc = true and the date 2026-12-09, one day after the first five-seed results (commit 75e4bb3). D4 removes a registered sub-criterion and its kill clause. D1 and D2 are marked more_lenient. The preflight dormancy gate was replaced after it returned NO-GO; the decision record says the manuscript discloses this with its date, and neither P4 nor M34 does. The registered P4-H4 clause against the shared dense bank (|BWT| at least 1.8 times smaller, KL at least 1.3 times lower) fails at 0.96 and 1.10 on Gemma-3-1B and at 1.27 for |BWT| on Gemma-2-2B, and the 'verbatim' scorecard does not list it. Paper 3. The decision record was written after the first five-seed campaign (commit fa6ee1d, 2026-12-08) and applied to the same five seeds. It sets the P3-H1 statistic and cross-family test (rows 7, 7b), the Gemma-2 budgets (rows 1, 9), the observer block (row 3), baseline tuning (rows 5, 6) and the Suite B1 headline cell (row 10, 'Not specified by the plan'), which P3 line 387 calls 'the registered headline cell'. The registered P3-H4 statistic is forgetting 'at matched target CE drop', confirmed at 5 times or more. It was never computed: the stored entry is possible = false because the curves were not logged, and P3 and M34 do not say so. M34 line 911 prints the claim as '2x less', which is the refutation bound, and line 912 prints 80% where 90% was registered. Paper 1 discloses its changes except one: the random-network twins went from one to five networks per seed after the first pass gave p=0.125 on four admissible seeds. Paper 2's undisclosed changes are in the findings on its verdicts and its metrics. I found no stored verdict that these changes would flip. No manuscript says where the plans are kept or when they were fixed.

Fix: Add a dated table of deviations; the Paper 4 code already writes one. Drop 'verbatim', 'unrevised' and 'without post-hoc revision'. State that the registered P3-H4 statistic was not computed. Restore the registered thresholds in Table tab:verdicts and list the failed dense-bank clause. Give a commit hash and date for each plan, and say that the reported runs reuse the seeds of an earlier campaign.

What would show this finding wrong: A passage in P3, P4 or M34 that lists these changes, or evidence that they were fixed before the first campaigns of 2026-12-08.

### F-5. '27 to 29 times lower forgetting' uses a different span size on each model, picked on test results, and much of it comes from gated storage and not from the SAE span

Severity high; new. Where: M34 lines 75, 88, 717, 923; P4 lines 80, 93, 334. Data: outputs/paper4/<model>/runs/c1_seed_*.json; summary.json keys suite_c1/validation_selection and controls. Plan: 2026-12-08-p4-plasticity-frontier/00_MASTER_PLAN.md line 148

Claim: 'Spans recruited per task raise accuracy to the level of LoRA, O-LoRA and LoReFT (37 to 41%) at 27 to 29 times lower forgetting KL than O-LoRA.'

Evidence: P4-H1 registers one arm on both models, dyn_sae_m256, and the stored field registered_arm says the same. The 27 is m=64 on Gemma-3-1B (0.7720 over 0.0284). The 29 is m=256 on Gemma-2-2B (1.3624 over 0.0471). Each is the size with the best test accuracy on that model, and the stored validation_selection block says available = false. The registered arm gives 6.2 times on Gemma-3-1B (KL 0.1243) with a held-out lift of -0.55 nats. The text names the sizes and does not say they were chosen on the test split. The comparison also does not isolate the span. The free-residual key-value arm has the same trigger gate and separate storage per task, and no SAE span. Its KL is 0.1382 and 0.1125, which is 5.6 and 12.1 times below O-LoRA, at final accuracy 0.355 and 0.391. So gated storage gives a factor of 6 to 12, and the span adds a further 1.1 to 5.3 at m=64 and m=256. On the earlier edited tasks alone (T1 to T5), every dynamic-span and free-residual arm on Gemma-2-2B is between 0.0002 and 0.0006, against 1.26 for O-LoRA. The controls that would test the span exist in p4_runner_core.py lines 462-490: a random subspace of equal size, a norm-matched free residual and router-gated PEFT. The stored controls block shows all three switched off, and neither paper says so. The title asks what SAE-span confinement buys, and no non-SAE span of equal size was run. The storage point was raised on 2026-12-09 (line 214); the choice of size was not.

Fix: Give the registered arm in the abstract (6.2 and 28.9 times), or both sizes on both models, and say that the per-model choice was made on test results. Put the free-residual factor in the same sentence. Run the random-subspace and router-gated controls before crediting the span.

What would show this finding wrong: A validation-split selection that picks m=64 on Gemma-3-1B and m=256 on Gemma-2-2B, or a random subspace of equal size whose forgetting KL is clearly higher than the SAE arm's.

### F-6. 'No comparison separates' block structure from random sparsity is contradicted by the paper's own Suite C3, and the win count used against it is wrong (3/5, printed as 2/5)

Severity high; new. Where: M34 lines 88, 97, 889, 925, 933, 1006, 1480; P4 lines 80 (abstract), 97, 506, 540, 557, 727. Data: outputs/paper4/<model>/runs/c3_seed_*.json, key arms/<arm>/summary

Claim: 'No comparison separates evolved or block-structured topology from matched-sparsity random masks, except a small retention lead inside a shared bank under Adam.' P4 abstract: 'on only 2/5 on Gemma-3-1B'.

Evidence: I recomputed the block mask against the random mask, both with 3,840 edges. Retained accuracy is higher for the block mask in all four model-by-optimizer cells. Under Adam the lead is +6.0 points on Gemma-3-1B (5/5) and +3.0 on Gemma-2-2B (5/5). Under Momentum-SGD it is +2.2 (4/5) and +6.2 (5/5). Under Momentum-SGD on Gemma-2-2B forgetting KL is also lower on 5/5 seeds (0.399 against 0.610). That is as strong as the Adam result the abstract names as the only exception. One comparison separates the other way: under Adam on Gemma-3-1B the random mask has the lower forgetting KL on 5/5 seeds (3.58 against 5.21). The 2/5 count is an error. Under Momentum-SGD on Gemma-3-1B the block mask has the lower KL on seeds 42, 137 and 1024 (0.569 against 0.687, 0.122 against 0.562, 0.687 against 0.719), and the stored sign_flip block has wins_a_lt_b = 3. Its two-sided p is 0.625, so the comparison is still unresolved. For evolved graphs the negative claim has no valid test behind it. The Suite B1 random mask was distilled on truncated data, had 132 and 195 active parameters against 69 and 80, and barely learned the edit; P3 line 432 says this comparison 'does not decide' the question.

Fix: Write: 'a block mask keeps 2 to 6 points more accuracy than a random mask of equal edge count in all four cells (5/5 in three of them) and does not beat a dense bank under Momentum-SGD; evolved against random topology was not tested'. Correct 2/5 to 3/5 at the ten places listed.

What would show this finding wrong: A recount of the c3_seed files that changes the sign of one of the four accuracy differences or gives 2/5 for the last count.

### F-7. Token decay is called the one mechanism that 'holds without qualification', but it switches the edit off and was run without a control that could have failed

Severity high; raised earlier, still in text. Where: M34 lines 88, 98, 770, 749-750, 834, 927; P4 lines 80, 95, 387. Data: outputs/paper4/<model>/summary.json, suite_c1/blind_generation/aggregated and controls

Claim: 'This is the one mechanism in the two series that holds without qualification.'

Evidence: The gate is exp(-0.5 max(0, s-3)). It is 0.030 at token 10 and 0.0002 at token 20, so most of a 48-token continuation is written by the unedited model. The unedited model's trigram repetition is 0.198 and 0.180; the decayed arms have 0.189 and 0.098. Return to about the base level is what closing any gate would give. The arm with s0=0, which has no target window, does the same (0.159 and 0.122), so the 'target window' is not what is tested. There is no control in which the base model continues the same four steered tokens. The paper states qualifications itself: the registered cure criterion holds on 4/5 seeds on Gemma-3-1B (line 770), and in Suite C2 repetition falls on 4/5 seeds and the pass rate rises on 3/5 for the SAE hybrid (line 834). On-topic external perplexity rises from 23.40 to 27.40 and from 26.10 to 32.05 (lines 749-750). Two things are not reported. The on-topic lift under the Pythia auditor falls from 0.44 to 0.17 and from 0.60 to 0.19 (under GPT-2 it goes from 0.10 to 0.09 and from 0.12 to 0.27). Persistence of the edit after the window was not measured: controls.token_decay_persistence is false and the persistence block is empty. In Mayo's (1996) terms the test is not severe. The review of 2026-12-09 (M9) made the central point.

Fix: Write that closing the gate after the target window returns the text to base-level repetition and gives up part of the on-topic lift. Remove 'without qualification' and 'mechanism'. Add the base-continuation control and the persistence measurement, both cheap, before calling it a cure.

What would show this finding wrong: A run in which decayed arms keep the undecayed on-topic lift past token 10 while repetition falls below that of the base model continuing the same four tokens.

### F-8. Two controls run after Paper 1's last edit remove its two attributions: memory and spacing to the posterior, and feature reuse to sparse graphs as 'the signature'

Severity high; raised earlier, still in text. Where: P1 lines 75, 314, 500, 502, 508. Data: outputs/paper1/knn_clone_control_10seed/analysis.json, picbreeder_positive_control/analysis.json, selector_ablated_ufr/runs

Claim: 'the posterior is what keeps the archive evenly spaced and free of returns' (314); 'the property that most clearly distinguishes it is memory' (508); 'it therefore appears to belong to the sparse graphs on which NEAT searches rather than to open-ended selection' (abstract).

Evidence: Memory. Nearest-neighbor novelty keeps an archive and has no posterior. In Table 1 it returns 7 times against 4 (seven seeds tie, p=0.25). With elitism copies barred from both, it returns 12 times against 8 (p=0.47), and its archive is wider on 10/10 seeds (spacing -0.449 against -0.498, p=0.002). With the paper's shift penalty added and copies barred, the two do not differ on spacing (0.011, Holm p=0.38) or returns (docs/clone-free-table1_2026-12-21.md). An exact archive is enough to explain the few returns. Uniform random parent choice is stored but absent from Table 1; it returns 189 times in 22,800, fewer than the ensemble without replay (649). Signature. The proxies were applied to the skull, butterfly and apple released with Kumar et al. Against random rewirings of their own parts, novel maps per live unit sit at the 12th, 51st and 37th percentile (Fisher p=0.82). Against Paper 1's random generator they sit at the 89th, 100th and 92nd percentile, which is the wrong side. Symmetry energy separates them from that generator (Holm p=0.048) and not from the rewirings (Holm p=0.39). A proxy that misses the networks in which the property was described cannot say whether the property belongs to sparse graphs or to selection. The manuscript dates from 2026-12-17 and the controls from 2026-12-20 and 21.

Fix: Replace 'the posterior is what keeps ...' with 'any score with an exact archive does this'. Put nearest-neighbor novelty without copies and uniform random selection in Table 1. Report the positive control in Section 7 and restate its conclusion as one about the proxies: they follow sparsity and activation mix and do not identify the human-bred genomes.

What would show this finding wrong: A copy-free comparison in which the selector returns less often than nearest-neighbor novelty at the paper's own 0.05 rule, or a proxy that places the three Picbreeder genomes outside both random distributions on the predicted side.

### F-9. 'Dense twins matching Gemma-3-1B (R²=0.9936)' is not a comparison with Gemma, and the parity rule beside it is misstated

Severity high; raised earlier, still in text. Where: P2 lines 84, 298, 374, Table tab:track1. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/layerize_dag.py line 769. Data: outputs/paper2/phase1_track1/summary.json, twin_parity_summary and stage2_controls/port_parity_summary. Record: docs/stage2-decisions_2026-12-09.md line 26

Claim: 'evolved circuits port losslessly ... into dense twins matching Gemma-3-1B (R²=0.9936) and Gemma-2-2B Matryoshka (R²=0.9609)'; 'strictly to behavioral parity (R² ≥ 0.99 or PSNR ≥ 38 dB)'.

Evidence: The twin's training target is evaluator.evaluate_batch([genome], coords)[0], which is the evolved network's own output. The two R² values are the mean fit of the SGD twins to those outputs. Evolution is scored on SAE concept fields and never fits an output of Gemma, so no number in Track 1 says how well a student reproduces the teacher, although the section calls the procedure distillation. The parity rule is also misstated. The stored criterion requires both bars, and the decision record requires excluding ports that miss them and reporting the count. By that rule 7, 10 and 13 of 30 ports fail on the three teachers. The lowest SGD-twin R² is 0.886 on Gemma-3-1B, -0.0001 on Gemma-2-2B and 0.258 on the torus. Table 1 uses all ports, the text says 'or', and the excluded counts are not given. Line 374 mentions the filter for one comparison only. The phrase was listed as a minor item on 2026-12-10.

Fix: Write 'dense twins that reproduce the evolved networks (mean R² 0.994 and 0.961)'. State that both bars are required, give the excluded count per teacher and compute Table 1 on admissible ports. Drop 'distillation', or report a fidelity to the teacher.

What would show this finding wrong: A stored R² computed against Gemma residuals, SAE activations or logits.

### F-10. Two registered Paper 2 statistics were replaced: H5's unrelated drift was redefined after the first campaign, and H1's archive spacing was swapped for winner spacing

Severity high; raised earlier, still in text. Where: P2 lines 84, 411, 423, 425, 486, 524, 649, 653, 888. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py lines 826-842. Data: outputs/paper2/phase3b_deepity_cure_l8/summary.json; outputs/paper2/phase2_observer_l8/summary.json paired_comparisons

Claim: 'the proposition library's continual-edit drift (0.112) is higher than LoRA, GCG, and direct-evolution baselines'; 'we have not determined the cause of the measured drift' (524); 'Its archive is more duplicate-heavy (Winner KoLeo = -8.43)' (425).

Evidence: H5. In the first campaign (commit 271b989, 2026-12-07) the library's drift was exactly 0 on all five seeds, as it must be when one text is edited in a set of separate texts. Commit 03d568b (2026-12-08) redefined the library arm as the larger of that drift and the edited text's own change on all other concepts. The code comment says this is so that it 'can NEVER report tautological 0.0 drift'. LoRA is still scored on one probe text per concept. In the rerun library_other_niche_drift_mean is 0.0 on 25/25 edits, and all of the 0.112 is artifact_offdiag_unrel_mean. So the cause is in the code, and the sentence that string-level editing does not leave other concepts untouched is contradicted by the stored file. Under the first definition the test could not fail; under the second it compares unlike quantities. H5's comparison with LoRA carries no evidence either way. PUBLICATION_ROADMAP.md item 2.2 recorded this diagnosis on 2026-12-15, before the last edit of the manuscript. H1. The plan registers archive KoLeo. The paper prints winner KoLeo, on which Full wins 5/5 against Raw and k-NN. On archive KoLeo Full is -1.185 against -1.111 for Raw (1/5, p=0.125) and -1.142 for k-NN (1/5). Only a figure caption (888) says that the table uses another KoLeo. The archive value contradicts line 425.

Fix: Take the 0.112 comparison out of the abstract, state both definitions, and say that H5's drift clause cannot be tested on separate texts. Print archive KoLeo in Table tab:observer as the registered metric, keep winner KoLeo as an added one, and correct line 425.

What would show this finding wrong: A nonzero library_other_niche_drift value in the rerun, a LoRA drift computed with the library's second definition, or a plan text that registers winner KoLeo.

### F-11. 'Three-part Deepity Cure' names an effect that was not measured

Severity high; raised earlier, still in text. Where: P2 lines 84, 460-480, 498-508, 524, 650, 805-810. Report: outputs/paper2/phase3b_deepity_cure_l8/PHASE3B_DEEPITY_CURE_REPORT.md line 3

Claim: 'Our three-part Deepity Cure raises valid niches from 0.0 to 56.8-67.4, grounds 100.0% of peak tokens under ISTA, and transfers to unseen Pythia-160M (AUROC=0.850) and GPT-2 (0.864)'.

Evidence: 'Deepity' means fluent text that makes no sense, and only the blind audit measures it. The stored verdict of the rerun is PENDING_BLIND_INSPECTION, so there is no cure to report. Each number in the sentence has a weaker reading. Niches: 0.0% of the template texts pass the naturalness filter, because their mean NLL is 6.0 against a cap of 4.2, so the count measures whether texts pass a perplexity cap. Three parts: the tight Mad-Libs arm already has the scrubbed bank and the 4.2 cap and gets 0.0 niches, so only the third part, a language model that writes the sentences, changes the count. No arm uses that language model without the novelty score. ISTA: the uncured Mad-Libs reference also has 100.0% (line 474), and so does the random null in Track 2B (line 805). Transfer: Mad-Libs has AUROC 0.744 and 0.676 at the same p, which is the Monte Carlo floor for every arm, so the p value does not separate the cured arms from it. In Track 2B the random null has the highest AUROC (0.642 and 0.671). The abstract does say that the audit was not repeated, and it still uses the word 'cure'.

Fix: Write that replacing templates by a language-model mutator raises the number of niches whose texts pass the perplexity filter from 0 to 57-67. Drop 'cure' and 'three-part' until blind ratings exist and an arm with the mutator alone has been run. Report transfer as a tested margin over Mad-Libs.

What would show this finding wrong: Blind ratings of the rerun's top-16 texts at or below the registered 15% incoherence bar, with the Mad-Libs arm above it, and an arm showing that all three parts are needed.

### F-12. The 38 dB cutoff has no stated basis, its strictness depends on picture contrast, and it decides which human-bred genomes count

Severity medium; new. Where: P1 lines 267, 449; P2 line 298. Code: scripts/run_kumar_alignment.py line 133. Data: outputs/paper1/kumar_alignment_10seed/summary.json twin_parity/per_seed; outputs/paper1/rconstruct_twins/summary.json statistics/parity/genomes; outputs/paper1/cyclic_forgetting/analysis.json part_b/genomes

Claim: 'a genome enters the novel-map and forgetting comparisons only if every required twin reaches R² ≥ 0.99 and a peak signal-to-noise ratio (PSNR) of at least 38 dB'.

Evidence: Origin. The Paper 2 plan writes 'PSNR ≥ 38-42 dB' (line 82) without a reason, and the code sets 38.0. No manuscript gives a reason; P1 line 267 says only that the rule was set after the first results. Meaning. With peak value 1, 38 dB is a mean squared error of 1.6e-4 for every picture, while R² is relative to contrast. The two bars coincide at a picture SD of 0.126. On the ten heroes (SD 0.032 to 0.275) 38 dB corresponds to an R² between 0.849 and 0.998, so the bar is about 70 times stricter for the highest-contrast picture than for the lowest. Paper 2 applies it to fields over corpus points, where a decibel bar has no visual meaning. Effect. In the hero table it never excludes a twin alone (0 of 20 twins; 7 fail only R², 4 fail both), so it does not drive that result, as already established. In the random-network comparison it alone excludes 8 of 60 genomes (27 pass both bars, 35 pass R²). In the cyclic-forgetting run of 2026-12-21 it alone excludes the skull and the butterfly: their six dense twins have R² 0.9946 to 0.9977 and PSNR 34.1 to 36.7 dB. On those two and on the apple the Picbreeder graph forgets 2.3, 2.7 and 5.0 times less than its twins, so the cutoff turns a three-genome positive control into one genome.

Fix: Drop the PSNR clause and the PSNR-based early stop. Keep one contrast-free bar on R², train to it, and print the main comparisons at several bars, for example 0.98, 0.99 and 0.995, with the excluded count per group. If a visual bar is wanted, set it in the encoder the paper uses, from the distance between two shifted views of the same picture.

What would show this finding wrong: A reason for 38 dB that was written before the first results, or a recount in which the clause alone excludes no genome in the random-network and cyclic-forgetting comparisons.

### F-13. Five-seed results are supported by one-sided p values and by intervals that the design cannot carry, and nulls are read as absence

Severity medium; raised earlier, still in text. Where: P1 line 265; P2 lines 84, 97, 374, 633; P3 throughout; P4 lines 271, 702; M34 lines 391, 417, 770, 889. Code: llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py lines 1032-1063

Claim: P2 abstract: '95% interval excluding zero'. M34 line 391: 'exact two-sided sign-flip tests'. P4 and M34: '10,000-resample 95% paired bootstrap CIs'.

Evidence: At five seeds the smallest two-sided sign-flip p is 0.0625. P1 line 265 says so, says that no five-seed comparison can pass its 0.05 rule, and withdraws its percentile-bootstrap intervals. The companions do not follow this. One-sided p values appear about 10 times in P2, 20 in P3, 8 in P4 and 28 in M34 (string counts). P4 and M34 quote percentile-bootstrap intervals, and the function that computes them says in its docstring that it 'undercovers at n = 5. Use paired_t_interval for inference'. I enumerated all resamples for 20,000 simulated sets of five normal differences: the nominal 95% interval covers 84%, and the paired-t interval covers 95%. P2 line 97 says that every Holm-adjusted p is 1.0 at five seeds, so its own family-wise standard supports none of its comparisons. A 5/5 count can support a direction that a plan fixed in advance, and little more. Nulls have the opposite problem: 'no comparison separates' and 'gives no protection against forgetting' are printed without an equivalence margin or a power statement. The one experiment with margins fixed in advance is P1's second factorial, and P1 does not print the margins.

Fix: Use the two-sided exact p and the paired-t interval everywhere. Say once that no five-seed comparison can pass 0.05. Keep one-sided tests for directions written in the plan. Replace the bootstrap intervals. Give a margin or the interval with every null, and raise to ten seeds the few comparisons that a conclusion needs.

What would show this finding wrong: A plan entry that fixes the direction for each printed one-sided p, or a check showing that the quoted bootstrap intervals keep 95% coverage at five pairs.

### F-14. What survives and how to divide it: one paper on the proxies, one short selector note, M34 as the negative result, and no standalone Paper 2, 3 or 4

Severity medium; new. Where: All five manuscripts; PUBLICATION_ROADMAP.md, 'Overall decision'

Claim: P4 abstract: 'Three reproducible mechanisms emerge.' P2 conclusion: 'yields sparse students with lower continual-edit interference than dense twins.'

Evidence: (A) A paper on the measure, from P1 Section 7 and P2 Track 1. It is the strongest unit. Survives: random sparse graphs use fewer novel maps than their own twins on 10/10 seeds (0.562 against 0.931 of live units, p=0.002) and have lower symmetry energy on 10/10; evolved fields on two Gemma teachers show the same gap under every search rule; the registered factorial separates neither selection nor growth; the proxies fail on the three human-bred genomes. Needs: the positive control and the cyclic-forgetting test in the text, an R²-only bar so that all three human-bred genomes count, a size-matched random arm in the P2 setting, one denominator throughout, and fresh seeds. (B) A selector note, from P1 Sections 4 to 6. Survives: with copies barred, wider spacing and fewer returns than both neural ensembles and pixel surprisal (10/10, Holm p=0.0195). It beats nearest-neighbor novelty on no archive measure. Needs: the copy-free table as the main table, nearest-neighbor novelty in place of the score in the objectness run, and one evaluation outside DINOv2 space. I doubt that this carries a full paper. (C) M34. Survives: the five fixed-span hypotheses are refuted; the eight-atom graft does not learn; static steering at matched lift costs 0.8 to 6 times its KL; gated per-task storage forgets little with or without an SAE span; a block mask keeps more accuracy than a random one. Needs: the three switched-off controls, float32 KL, the registered arm as headline, a behavior-matched random mask, the table of deviations, and ten seeds for any positive statement. P3 and P4 should not go out separately; P4's abstract (line 80) still quotes Paper 3 values that Paper 3 has replaced (25.3 to 26.1% against 22.1 to 24.5%). (D) P2 Tracks 2 and 3 as a technical report of refuted hypotheses, with no forgetting claim. The Matryoshka breadth lead (58.8 against 37.8 niches, 5/5; whitened Gram rank 29.2 against 24.1, 5/5) is worth a replication. It is not yet a result about dictionary type, because the two dictionaries also differ in width, training rule and concept bank, and the external transfer check favors JumpReLU (AUROC 0.857 and 0.883 against 0.779 and 0.821).

Fix: Write A first, because its evidence is complete apart from the P2-setting random arm. Decide on B after the copy-free table is in. Finish M34's controls before submission. Archive P2, P3 and P4 as technical reports, and cite them only for methods.

What would show this finding wrong: A result outside this list that keeps its sign after the matched-adaptation, Fixed-Goal, copy-free, positive-control and registered-arm checks.

### F. Checked and found correct

- The plans for Papers 2, 3 and 4 were committed to the vault before the first five-seed results of each campaign: 6b04fe4 (2026-12-06 14:07) before daef474 (16:25); ae733cc (2026-12-07 14:33) before fa6ee1d (2026-12-08 00:40); 44e1aac (2026-12-08 12:18) before 75e4bb3 (23:39). P4 says that its 70% targets came from an earlier leaky diagnostic.
- P2 line 376: the ten-seed ratios 2.35 and 3.54, the Fixed-Goal ratio 1.263 and p=0.660 match the stored ten-seed file.
- P2 discloses two changes made after the first campaign, the held-out null split and the concept-consistent EoT margin (lines 84, 97, 663), and says that the H1 kill criterion fires (lines 425, 649).
- P1 discloses its main decisions made after results were seen: ten seeds, the parity rule and 40 dB target, the dropped stepping stone, and the live-unit denominator (lines 263, 267, 486, 510).
- P1's account of the second factorial (lines 496-498) matches the pre-registration document, its amendment before the registered run, and its decision rule ('unresolved at ten seeds').
- P1's late-revisit totals reproduce from stored logs: 4 (RFF-BLR), 7 (nearest-neighbor), 94 and 649 (ensembles), 1,325 (pixel surprisal, in its own pixel space).
- The kill thresholds printed for P3-H1 to P3-H5 and P4-H1 to P4-H5 agree with the plans, apart from the omissions listed in the findings, and the printed verdicts agree with the stored verdict fields.
- P3-H4 is refuted in all four dormancy cells on Gemma-3-1B, so the choice of headline cell did not change that outcome.
- The Suite C1 and Suite C3 means printed in P4 and M34 that I checked reproduce from the per-seed files; the only error found is the 2/5 count.
- The random-network twin result does not depend on the later increase in sample size for symmetry energy: 10/10 and p=0.002 with one network per seed and with five.
- M34's limitations paragraph discloses the truncated distillation of the random mask, and line 898 discloses that three targets came from leaked splits.
- The known defect in the matched-adaptation frontier code does not affect the stored values, according to docs/audit-verification_2026-12-15.md [L2]. I recomputed the ratios, win counts and p values from the per-seed values.

### F. Not checked

- Whether 38 dB has a source before the Paper 2 plan, for example in the code released with Kumar et al. I do not know.
- The proofs of the theorems and any novelty claim against the literature.
- The per-step forgetting curves behind the matched-adaptation control. I used the stored interference values at each level.
- Whether the same control would remove the Track 3 ratios. It was never enabled for Track 3.
- Whether Paper 1's gain in objectness margin (Holm p=0.035) holds under a model outside the search. No stored run scores it that way; the held-out critic scores detail.
- Whether the low forgetting of the Suite B1 random mask comes from its truncated distillation, its larger parameter count or its failure to learn.
- Whether the Matryoshka breadth lead comes from dictionary type, width or concept bank.
- Blind coherence of the Paper 2 texts. No ratings of the rerun exist.
- Whether replacing the P3-H1 cross-family test changed any clause other than the one described. The soft-prompt clause fires under both versions.
- M34's appendices after the scorecards, apart from the statistics-table row quoted, and the figures in all five manuscripts.

## L12. Literature, Papers 1 and 2

P2 is not ready on literature grounds. Its premise, that language models hold fractured representations that forget catastrophically, is stated as fact, and no cited paper tests it. Its claim to an untested quadrant fails against work it does not cite. Six attributions in its main results and discussion are wrong or reversed.

P1 is in better shape. Most of its citations say what it says they do. But its closing inference conflicts with its own main sources without telling the reader, its main baseline carries the wrong paper's name, and its novelty sentence is false as written.

On the 38 dB cutoff: the doubt is justified. I found no source for it, and gradient-trained twins of the published skull and butterfly would fail it. It is not what drives P1's hero result, though. Among the ten heroes, four are admitted at 30, 34 or 38 dB alike, because every hero that misses 38 dB also misses R2 >= 0.99. Across P1's 100 stored genome audits, 38 dB alone excludes 9. Present it as your own choice, print the sensitivity counts, and use about 34 dB if you want a bar tied to the published twins (finding 4).

The bibliographies are mostly sound. I found no entry that looks fabricated, and the author errors from earlier rounds are fixed.

### L12-1. Language models are said to have fractured representations that forget catastrophically, on sources that did not test this

Severity critical; raised earlier, still in text. Where: P2 l.84, 91, 93 and the teacher labels in Table 1 (l.118-131); kumar2025fer, lehman2026ufr, elhage2022superposition

Claim: P2 says SGD inside pretrained language models 'forms Fractured Entangled Representations (FERs) that shatter under weight perturbation and forget catastrophically during localized updates'. It then builds its question on 'a frozen, internally FER' model.

Evidence: Kumar et al. (arXiv:2505.11581, section 5.1) give prompting examples from GPT-3 and GPT-4o. They treat the GPT-3 counting failure as clear evidence, but their overall conclusion is only that the behavior is suggestive. They perturb and fine-tune no language model; the weight sweeps are on three image-drawing CPPNs. Lehman and Stanley (arXiv:2611.11020, read in full) fine-tune networks for a one-dimensional function and for Picbreeder images, and no language model. Elhage et al. (arXiv:2209.10652, abstract) study toy models, so 'millions of features' in pretrained models needs another source, such as Templeton et al., which P2 already cites.

Fix: State the fractured teacher as a hypothesis in l.84, 91 and 93, or measure it with single-weight sweeps and masked fine-tuning on the teacher. Label the teacher 'gradient-trained' in Table 1.

What would show this finding wrong: A weight-perturbation or fine-tuning experiment on a pretrained language model in either cited paper.

### L12-2. The 'untested quadrant' has already been entered from several sides

Severity critical; raised earlier, still in text. Where: P2 l.93, 110, 115 and Table 1 (l.118-131, especially l.126); missing Do et al. 2026, Sheppard et al. 2026, Xu 2026 and symbolic distillation

Claim: 'Existing distillation methods leave this quadrant untested': a gradient-trained teacher and a unified, factored student.

Evidence: (1) Do et al. (arXiv:2606.19941, sections 2.3 and 3.2, Table 1) take a gradient-trained dense network, prune near-duplicate units and retrain. They get partly compositional networks on the Picbreeder images with no unified teacher: scores of 0.05 to 0.28, against 0 for three other pruning methods and 0.57 to 0.86 for Picbreeder. (2) Sheppard et al. (arXiv:2611.11862) and Kevin Xu's UT Austin honors thesis (May 2026, abstract page at nn.cs.utexas.edu) push gradient-trained CPPNs toward the same target with a regularizer. (3) Evolving a compact student to imitate a trained network is established in genetic programming. Dhar, Fong and Motani (GECCO 2026, arXiv:2507.22767) call it the standard pipeline, and Shmuel et al. (2026, 10.1007/s00521-026-12067-2) fit evolved expressions to hidden-unit activations. (4) Earle et al. (arXiv:2605.23908, App. C.1) repeat the weight sweep on one genome, so the 'No' at l.126 is wrong. P2 cites none of the works in (1) to (3). As far as I read, the symbolic-distillation papers do not measure feature reuse, so P2's audit remains its own.

Fix: Narrow the claim to what my searches left standing: no work found uses a language model's SAE features to select evolved networks and then audits their internal reuse. Add rows for these lines of work and correct the Earle row.

What would show this finding wrong: Evidence that Do et al. start from something other than a gradient-trained dense network, or that the symbolic students are not evolved.

### L12-3. P1's closing inference conflicts with its own main sources, and the reader is not told

Severity high; raised earlier, still in text. Where: P1 l.75, 84, 103, 486, 502, 508, 512; kumar2025fer, do2026compositionality; missing Huizinga et al. 2018 and Xu 2026

Claim: The reuse signature 'appears to belong to the sparse graphs on which NEAT searches rather than to open-ended selection', and a future test 'will need a measure on which evolved networks and random ones of the same size differ'.

Evidence: New this round: Kumar et al. (section 6.2) suggest the opposite, that open-ended search may matter more than NEAT, because objective-evolved NEAT networks were bloated. Huizinga, Stanley and Clune (Artificial Life 24(3):157-181, arXiv:1704.05143) compared 9,585 Picbreeder genomes with ten NEAT-grown null graphs each, matched in node and connection count. The bred genomes were more modular and more hierarchical, though the effects are small (median residual modularity 0.0039). Kumar et al. credit Huizinga et al. with the first single-connection sweeps (Fig. 6 caption); P1 l.84 and l.103 credit Kumar et al. alone. Xu's thesis (abstract only) reports metrics that separate evolved from gradient-trained CPPNs. Raised on 12-20: Do et al. (Table 1) score equally sparse pruned networks at 0 and Picbreeder at 0.57 to 0.86 under single-weight perturbation. Their sparse networks are gradient-trained, not random. P1 cites the paper only for a sparsity confound.

Fix: Say in l.502 and l.508 that the result conflicts with these reports, and name the measure each used. Limit the inference to novel-map counts and symmetry energy. In l.512, name the two measures that already exist and run them on the evolved and random genomes. Cite Huizinga et al. at l.84, 99 and 500.

What would show this finding wrong: A passage in P1 that states the disagreement, or a reading of Huizinga et al. in which the null graphs are not size-matched.

### L12-4. The 38 dB parity bar has no source, and published twins would fail it

Severity high; new. Where: P1 l.267, 449, 500, 512; P2 l.298, 349

Claim: A twin counts only at R2 >= 0.99 and PSNR >= 38 dB (P2 l.298 says 'or'). P1 l.512 concludes that gradient descent 'cannot draw most of the images evolution produces'.

Evidence: No cited paper that I read sets a PSNR or R2 bar for matching networks. 38 dB is a mean squared error of 1.6e-4. Kumar et al. (Fig. 13, read off the plot) end near 4e-4 for the skull and butterfly and 2.5e-5 for the apple, about 34, 34 and 46 dB, and report no difficulty. Lehman and Stanley's butterfly baseline is near 33 dB. The repository's own run of their protocol gives 34.7-36.7 dB (skull), 34.1-36.1 (butterfly) and 41.9-42.4 (apple), all with R2 above 0.994 (docs/sweeps-and-cyclic-forgetting_2026-12-21.md, l.86, and its stored units). So 38 dB alone rejects two of the three founding comparisons.

Genomes admitted at 30/34/38/40 dB with R2 >= 0.99, counted from P1's stored audits: heroes 4/4/4/2 of 10; RFF-BLR 6/6/5/5 of 10; RND 7/7/7/6 of 10; random graphs 29/28/22/17 of 50. The 38 dB column reproduces the printed counts. On PSNR alone, seven of ten heroes reach 38 dB, so 'cannot draw most' fails by P1's own bar.

Training budgets also differ: 6,000 to 10,000 steps with restarts in P1, 50,000 in Sheppard et al., 100,000 in Kumar et al. The nearest published convention I found is a video-quality table that rates PSNR above 37 dB as excellent to viewers (EvalVid, Klaue et al. 2003, 10.1007/978-3-540-45232-4_16, Table 2). It says nothing about comparing networks.

Fix: Say the bar is the author's own choice. Print the counts above and the R2-only counts. For a bar tied to the literature, use about 34 dB together with R2 >= 0.99. Replace 'cannot draw' with 'did not reach our bar within this budget', and train the stalled twins for about 100,000 steps before claiming more. Write 'and' in P2 l.298, as the exclusion code does.

What would show this finding wrong: A published network comparison that uses 38 dB, training logs from Kumar et al. with errors below 1.6e-4 for the skull and butterfly, or a recount of the stored audits that differs.

### L12-5. What P1 says distinguishes its selector is shared with work it cites or omits

Severity high; raised earlier, still in text. Where: P1 l.99 (last sentence), 101, 182, 508; tang2024beacon; missing Kirschner and Krause 2018, Salehi et al. 2021 and 2022, Gaier et al. 2018

Claim: 'What distinguishes our selector from all of these is a closed-form posterior with an explicit noise model and a covariance that only contracts', and the property that most clearly distinguishes it 'is memory'.

Evidence: BEACON (arXiv:2406.03616), one of 'these', does novelty search with a closed-form Gaussian-process posterior, explicit Gaussian noise and a posterior covariance never above the prior. Kirschner and Krause (COLT 2018, PMLR 75, arXiv:1801.09667) give the same score up to the factor one half, with input-dependent noise and the same noise-weighted precision update. New this round: SAIL (arXiv:1806.05865, section 3) uses Gaussian-process uncertainty as part of the fitness inside MAP-Elites. BR-NS (GECCO 2021, arXiv:2104.03936) replaces nearest neighbors in evolutionary novelty search with a random-network-distillation error, and defines measures of cycling, where old populations become novel again. That anticipates P1's RND arm and its revisit rate. The same authors (arXiv:2205.03162) argue that returning to visited regions is often useful, which P1's use of revisits as a failure measure must answer.

Fix: Claim only the combination my searches did not find: this score on frozen image embeddings as the parent selector for CPPN evolution, with a shift-based noise estimate. Cite these works at l.99-101 and l.182, and defend the revisit rate as a measure.

What would show this finding wrong: BEACON lacking a closed-form posterior or a noise term, or a term in P1's score that Kirschner and Krause's lacks.

### L12-6. Baseline B is Lehman and Stanley's novelty search, but it is labeled ASAL

Severity high; raised earlier, still in text. Where: P1 l.86, 99, 277, Table 1 and text; P2 l.107, 124, 401; kumar2024asal; Lehman and Stanley 2011 missing from P1

Claim: P1 l.99 gives ASAL 'a k-nearest-neighbor novelty score in a frozen embedding space, which is our Baseline B', and l.277 sets k = 15 in DINOv2 space. P2 l.107 calls ASAL 'static CLIP k-NN novelty'.

Evidence: ASAL (arXiv:2412.17799v2, Eqs. 3 and 4) scores similarity to the single nearest neighbor, within one simulation's history or within a set. Its experiments use CLIP and artificial-life simulations, not CPPN images. The mean distance to k neighbors with k = 15 is Lehman and Stanley's setting: ALIFE XI 2008, and Evolutionary Computation 19(2):189-223, 2011, Table A1. The repository's control (docs/knn-clone-control_2026-12-20.md) finds that k = 1 reverses P1's spacing result, so the label decides which published method P1 claims to beat.

Fix: Rename the arm 'k-NN novelty search (Lehman and Stanley, 2011), k = 15, DINOv2' throughout. Add the reference to P1; P2's bibliography already has it. Report a k = 1 arm if ASAL is named at all.

What would show this finding wrong: An ASAL equation or configuration that uses k = 15.

### L12-7. P2 does not cite the work that already evolves fluent text against SAE latents

Severity high; raised earlier, still in text. Where: P2 l.84, 95, 107, 110, 223-262 (especially l.256); missing ContextBench, ADAPT and Thompson et al.

Claim: P2 presents SAE-scored evolved text, a 'two-sided bandpass naturalness floor' and a language-model mutator as parts of its framework and names no precedent.

Evidence: ContextBench (ICLR 2026, arXiv:2506.15735, pages 1-9 read) optimizes fluent text for 205 SAE latents from Gemma-2-2B and Llama. One of its variants uses a language model as the mutation operator (section 4.2). It reports only outputs with cross-entropy between 3 and 9, because very low values often mean repetition and high ones are not fluent (section 3.2). P2 l.256 gives the same reason for its band. ADAPT (arXiv:2602.17867) maximizes single SAE latents of Gemma 2 2B with a self-cross-entropy penalty. Evolutionary prompt optimization comes from Thompson et al. (arXiv:2402.01702). ContextBench section 3.2 also documents shortcuts such as inserting the target token, which fits the 'shallow lexical triggers' of l.95.

Fix: Cite the three papers at l.95, 107 and 256. Claim only what remains: an archive that seeks many latents at once under a posterior-variance term.

What would show this finding wrong: A citation to any of the three in P2, or evidence that ContextBench does not target SAE latents.

### L12-8. The 'Lehman-Stanley double dissociation' is not in the cited paper, and P2 measures something else

Severity high; new. Where: P2 l.298 (criterion C4), 365, 374, 574; lehman2026ufr

Claim: 'Incompatible edits raise Sparse-DAG adaptation error (0.284 to 0.800 and 0.370 to 0.781), consistent with the Lehman-Stanley double dissociation.'

Evidence: The term does not occur in arXiv:2611.11020 (main text and appendices searched). The paper's contrast is about forgetting on held-out pixels: the evolved network forgets least on four compatible tasks, while on the incompatible task every treatment forgets and it has no advantage (Figs. 8 and 17). P2 instead reports that the sparse graph fails to fit the incompatible edit. That is a failure to adapt. P2's own Track 3 (l.574) finds that forgetting falls under the incompatible edit, the reverse of the source's pattern.

Fix: Drop the attribution. Call the result a failure to fit the incompatible edit, and report forgetting under incompatible edits for every arm beside it.

What would show this finding wrong: A passage in the source that uses the term or predicts higher adaptation error for the evolved network.

### L12-9. P2 answers Barin-Pacela et al. with the check their paper reports as ineffective

Severity high; new. Where: P2 l.524, 104, 95 and the abstract's '100.0% of peak tokens under ISTA' (l.84); barinpacela2026stop

Claim: 'Addressing Barin-Pacela et al.'s two out-of-distribution bottlenecks, 5-step ISTA refinement against frozen W_dec verifies 100.0%' of peak-token concepts.

Evidence: The paper (UAI 2026, PMLR 337:364-412, arXiv:2603.28744, section 4.3 and conclusion) tests this step. Per-sample sparse coding on the frozen SAE dictionary, including a warm start from the encoder's codes, does not meaningfully improve recovery. The authors name the learned dictionary as the limiting factor. P2's routine is that warm start: it begins from the encoder's codes (llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py, l.115 on). A code cosine of 0.99993 shows that the encoder and ISTA agree on that dictionary. It does not show that the dictionary's directions are right.

Fix: Describe it as an encoder-consistency check. Remove it as evidence of grounding in the abstract, and from the l.104 sentence that says the checks 'target each critique'. List dictionary error as an open limitation.

What would show this finding wrong: A result in the paper where refinement on a learned SAE dictionary restores out-of-distribution recovery.

### L12-10. Three of the four papers cited for a modularity-accuracy tradeoff report better or equal performance

Severity high; new. Where: P2 l.578, 660 (boundary condition ii), 110; clune2013modularity, ellefsen2015forgetting, mengistu2016hierarchy, kashtan2005mvg

Claim: P2 calls NEAT's higher validation score 'a modularity-accuracy tradeoff of the kind described by' Clune et al. and Ellefsen et al. It concludes that 'modularity trades against accuracy' with all four citations. l.110 cites the four for modularity reducing catastrophic forgetting.

Evidence: Clune et al. (arXiv:1207.2743, Fig. 2) report that networks evolved with a connection cost are more modular and perform better (median 1.00 against 0.98). They mention an overhead only for optimal designs in earlier work. Ellefsen et al. (10.1371/journal.pcbi.1004128) report higher scores for the more modular treatment (0.94 against 0.78 over 80 environments), with a loss only when the cost is overweighted. Mengistu et al. (10.1371/journal.pcbi.1004829) report similar final performance reached in fewer generations. Kashtan and Alon (PNAS 102:13773) support a cost, but in circuit size (11 gates against 10). For l.110, only Ellefsen et al. measure forgetting; the other three measure how fast networks adapt to new goals.

Fix: Say that P2's result differs from Clune et al. and Ellefsen et al. Cite only Kashtan and Alon for a cost. Limit the forgetting citation to Ellefsen et al.

What would show this finding wrong: A passage in Clune et al. or Ellefsen et al. reporting lower performance for the more modular networks at their default settings.

### L12-11. Earle et al. are cited for the reverse of their memory result, and for a replication that was not run

Severity high; raised earlier, still in text. Where: P2 l.107, 126, 401, 423, 649; earle2026vlmpicbreeder

Claim: In VLM-Picbreeder 'prompted judges collapse into auto-sycophancy without ad-hoc memory truncation'. P2's rubric judge is 'replicating' it and 'reproduces VLM-Picbreeder mode collapse'.

Evidence: In Earle et al. (arXiv:2605.23908v2, first 100,000 characters read) collapse and duplicates occur with no memory and no exploration noise. One turn of memory largely prevents repeats, and diversity peaks with the full history. Self-agreeing loops are offered only as a possibility for ten turns of memory. Their models choose parents from 15 images and do not score text against a rubric. P1 l.99 and l.103 describe the paper correctly, so the two manuscripts disagree.

Fix: Use P1's description in P2. Call the P2 arm a rubric judge of the author's own design, motivated by Earle et al.

What would show this finding wrong: A result in Earle et al. in which truncating memory restores diversity.

### L12-12. 'Exact UFR+X' is a different network, and the Adam-versus-SGD reading leaves open a confound the source names

Severity high; raised earlier, still in text. Where: P2 l.298, 360, 363, 374, 576 and the tables at l.345-372 and l.536-566; lehman2026ufr

Claim: Criterion C4 is an 'exact UFR+X' test on the layerized network 'plus exact-zero off-support weights'. Switching that arm from Adam to SGD lowers forgetting by 3.89 to 43.77 times, which P2 reads as support for its proposition about Adam.

Evidence: In Lehman and Stanley (arXiv:2611.11020, App. F), UFR+X adds X new GELU units per layer with outgoing weights near 1e-6. They are deliberately not zero, because zero weights are frozen. P2's arm is instead their App. C control, where all layerized connections train. They report much worse forgetting there and say it fits the free-capacity idea. New this round: App. C also swaps Adam for momentum SGD. The controls then seem to improve, but largely because they stop fitting the new targets. P2 prints the target-adaptation ratio for Adam only, so the reader cannot rule this out.

Fix: Rename the arm 'unmasked layerized UFR' and cite App. C for it. Report target adaptation for every SGD arm and compare forgetting at matched adaptation.

What would show this finding wrong: A printed adaptation ratio for the SGD arm that is close to the Adam arm's.

### L12-13. The opening premise overstates Woolley and Stanley and omits later aimed searches

Severity medium; raised earlier, still in text. Where: P1 l.75, 82, 99; P2 l.107; woolley2011deleterious; missing Gaier et al. 2019 and Dean and Cheney 2024

Claim: Users evolved images 'that no search aimed at those images would have found', and aimed evolution 'could not' reach them. P2 says the forms are 'unreachable by direct objectives'.

Evidence: Woolley and Stanley (GECCO 2011, full text) ran 20 trials on each of six Picbreeder images. Two simple shapes were matched in 14 and 11 trials and an eye in one; the three complex images were never matched. Gaier, Asteroth and Mouret (GECCO Companion 2019, 10.1145/3319619.3321897) aimed MAP-Elites at user-evolved images and came much closer than NEAT, though not to a perfect match. Dean and Cheney (ALIFE 2024, 10.1162/isal_a_00828) combined NEAT, Fourier inputs and gradient steps and recovered the shape and some detail of Picbreeder images. P1's own twins are also a search aimed at the image, and seven of ten heroes reach 38 dB.

Fix: Write that objective-driven NEAT failed on the complex images and matched the simple ones in some runs. Cite the two later papers and drop 'no search'.

What would show this finding wrong: A result table in Woolley and Stanley with zero successes on all six targets.

### L12-14. P1's forgetting null omits the source's own control that predicts it

Severity medium; new. Where: P1 l.103, 488; lehman2026ufr, kumar2025fer

Claim: P1's evolved networks, fine-tuned as dense networks, forget as much as their twins (5/10, p = 0.88). P1 says the null 'does not test their hypothesis', because the source's protocol is masked, cyclic and drawn from weight sweeps.

Evidence: Lehman and Stanley ran the unmasked version (App. C): when all layerized connections train, forgetting is much worse. P1's null therefore agrees with their control. They also tested two targets made by an image-editing model, not by a sweep (section 5.3, App. E). The evolved network forgot less on both by CLIP distance and on one by pixel loss, so the origin of the target is not the main difference. For the sparse twins that miss parity, Kumar et al. (App. B, Fig. 12) report that gradient descent failed on the raw evolved topology on all three seeds. P1 does not cite that.

Fix: Say that the null agrees with their unmasked control. Cite App. C, App. E and Kumar et al. Fig. 12. The repository now holds a masked cyclic run (docs/sweeps-and-cyclic-forgetting_2026-12-21.md); report it or say that it exists.

What would show this finding wrong: A passage in P1 that already reports the unmasked control.

### L12-15. Nine smaller misattributions

Severity medium; new. Where: P1 l.86, 88, 99, 101, 103, 216, 484, 486; P2 l.95, 104; keys in the evidence

Claim: Each sentence credits a source with something it does not say, or says differently. Item (a) was raised on 12-20 and is still in the text; the others are new.

Evidence: (a) P1 l.88: Mavor-Parker et al. (arXiv:2102.04399, Eq. 3) subtract the noise estimate; P1 says they divide. The 12-09 review made the same mistake. (b) P1 l.216: Schwartenbeck et al. (eLife 8:e41703) split expected free energy in Eq. 7 into parameter exploration, hidden-state exploration and realizing preferences. Risk and ambiguity do not appear in Eqs. 5-7, so P1's form is a rearrangement. Millidge et al. (arXiv:2004.08128) question where the exploration term comes from, and P1 does not mention this. (c) P1 l.101: Henaff et al. 2023 (arXiv:2306.03236) compare counts, RND and ICM as global bonuses; a global elliptical bonus appears only in an appendix. (d) P1 l.484: Sheppard et al. say one network has many redundant and regular units. 'Because' and 'near copies' are P1's words. (e) P1 l.486: Do et al.'s width result bounds the volume of solutions (Prop. 5.1), so agreement 'in sign' with a novel-map fraction is weak support. (f) P1 l.103: UFR+X names a network treatment, not an effect. (g) P1 l.86, 99: the fooling result belongs to Nguyen et al., CVPR 2015, which P1 lacks. The Innovation Engines paper also reports many recognizable images, some resembling butterflies and skulls. (h) P2 l.104: Leask et al. (arXiv:2502.04878, abstract) compare dictionary sizes; dependence on the random seed is Paulo and Belrose (arXiv:2501.16615). (i) P2 l.95: the abstracts of Heap et al. and Arad et al. do not discuss search that exploits lexical triggers.

Fix: Correct each sentence as listed. Add Nguyen et al. CVPR 2015 and Millidge et al. to P1, and Paulo and Belrose to P2.

What would show this finding wrong: For any item, the passage in the cited paper that says what the manuscript attributes to it.

### L12-16. Bibliography corrections

Severity low; new. Where: P1 references.bib: kumar2024asal, earle2026vlmpicbreeder, tang2024beacon, friedman2023vendi. P2 references.bib: kumar2024asal, earle2026vlmpicbreeder, engels2024darkmatter, lad2024stages, nikankin2024heuristics, bussmann2025matryoshka

Claim: These entries have a wrong year, or list a preprint where a published version exists, or lack an identifier.

Evidence: Checked against Crossref, arXiv and OpenAlex. kumar2024asal: Artificial Life 31(3):368-396, 2025, 10.1162/artl.a.8. engels2024darkmatter: TMLR, March 2025, not 2024. lad2024stages: NeurIPS 2025, title without the leading 'The', 10.52202/085713-4332. nikankin2024heuristics: ICLR 2025. bussmann2025matryoshka: ICML 2025, PMLR 267. earle2026vlmpicbreeder: DOI 10.1145/3795095.3805186 is missing. tang2024beacon: add volume 5(7), pages 3116-3127. friedman2023vendi in P1 is never cited, and lists arXiv 2022 where P2 lists TMLR 2023. The ASAL journal version and the unused Vendi entry were already noted on 12-20.

Fix: Update the entries as listed and delete the unused Vendi entry from P1.

What would show this finding wrong: A publisher record that disagrees with these details.

### L12. Citation entries confirmed against a primary record

`kumar2025fer`, `lehman2026ufr`, `do2026compositionality`, `sheppard2026ufo`, `earle2026vlmpicbreeder`, `tuyls2026repexp`, `mavorparker2022aleatoric`, `henaff2022e3b`, `henaff2023global`, `woolley2011deleterious`, `tang2024beacon`, `bahlousboldi2025dns`, `baid2025asalpp`, `khajehabdollahi2025expedition`, `schwartenbeck2019curiosity`, `nguyen2015innovation`, `lehman2011novelty`, `clune2013modularity`, `ellefsen2015forgetting`, `mengistu2016hierarchy`, `kashtan2005mvg`, `elhage2022superposition`, `chanin2024absorption`, `wadhwa2025circuitdistill`, `luo2026rcd`, `skean2025layer`, `wu2025axbench`, `kantamneni2025sparseprobing`, `karvonen2025saebench`, `heap2025random`, `leask2025noncanonical`, `li2025saeillusion`, `arad2025output`, `peng2025saeunknowns`, `barinpacela2026stop`, `choudhury2026bedllm`, `bussmann2024batchtopk`.

### L12. Earlier errors now fixed

- P2 luo2026rcd: authors corrected (Wenshui Luo, Jialiang Tang, Jie Yang, Chen Gong)
- P2 barinpacela2026stop: key, author names and venue (UAI 2026, PMLR 337) corrected
- P2 li2025saeillusion: first author corrected to Aaron J. Li
- P2 choudhury2026bedllm: authors corrected
- P2 peng2025saeunknowns: venue corrected to ICML 2026, PMLR 306
- P2 heap2025random: title corrected; the ICLR 2026 venue is now confirmed
- P2: the citation to the author's own visual paper now uses one key, dennis2026visual
- P1 now cites athalye2018eot, sablayrolles2019koleo, earle2026vlmpicbreeder, henaff2022e3b, mavorparker2022aleatoric and sheppard2026ufo
- P1: DeLeNoX is described correctly
- P1: the phrase 'precluding limit cycles' is gone
- P1: Earle et al. are described accurately at l.99 and l.103 (P2 still is not corrected)
- P1 l.267 and l.449 now state the parity rule and the number of excluded genomes

### L12. Not checked

- Kumar et al. training errors: read from the plotted curves in Fig. 13, not from logs
- Ellefsen et al., Mengistu et al., Kashtan and Alon, and Schwartenbeck et al.: read through a page extractor, not page by page
- Earle et al.: text after the first 100,000 characters
- Do et al. and Sheppard et al.: appendices after page 14, except Do et al. Table 1
- Huizinga et al.: supplementary information
- Xu 2026 thesis: abstract page only
- Dhar et al. 2026 and Shmuel et al. 2026: page extracts only
- ADAPT and Dean and Cheney 2024: partial text only; Thompson et al. 2024: abstract page only; ContextBench: pages 1-9 only
- Abstracts only: Elhage, Leask, Heap, Arad, Kirk, Paulo and Belrose, Millidge
- mcdougall2025gemmascope2: author list not found on the DeepMind blog or by search
- kirk2024rlhf, zhang2024omni and faldor2025omniepic: authors and titles match arXiv, but the ICLR venue was not confirmed
- P2 citations not reopened: anisotropy and attention sinks (ethayarajh, timkey, xiao, sun, godey), prompt and adversarial robustness (sclar, schwinn, robey, zou), QDAIF, llmjudge, park2023lrh, templeton2024scaling, FitNets, DreamCoder, Stitch
- P1 standard entries not re-fetched, including NEAT, CPPN, Picbreeder, BALD, deep ensembles, RND, RFF, DINOv2, CLIP and the Friston papers
- Novelty searches were limited. No direct precedent was found for closed-form or elliptical novelty in evolutionary search beyond BEACON, for clone or elitism effects in novelty search, for SAE features as quality-diversity niches over text, or for language-model features distilled into evolved networks. A failed search does not show absence
- P3, P4 and M34 are outside this scope

## L34. Literature, Papers 3 and 4 and the merged draft

The literature section does not support the merged draft (M34) as written. Two claims fail. First, the finding M34 presents as holding without qualification, that a per-token decay removes repetition loops, was already reported by two works it cites. One of them used Gemma-2-2B at the same layer. Second, the sentence that no editor confines residual writes to a pretrained SAE subspace is contradicted by MicroEdit, which the same paragraph cites. The negative result on SAE confinement can still be published, but it has to be set against earlier tests that the draft misdescribes or omits. Its main explanation, that little is forgotten because little is learned, is a known relation, and Biderman et al. treat it as the trivial case. The stronger result is the comparison at similar accuracy, recruited spans against adapters. That comparison needs a trigger-gated LoRA arm and a random-span control before it can be credited to the SAE span. What I did not find in earlier work is a NEAT-evolved DAG inside an SAE span tested for continual forgetting under registered kill criteria. Bibliography: of 79 external entries in scope, 74 match a primary record and five are correct preprint entries that now have a published version. One shared entry has the wrong year.

### L34-1. The token-decay result, presented as the one unqualified finding, was already reported by works the draft cites

Severity critical; new. Where: M34 l.88, l.98, l.123, l.769-770, l.927; P4 l.80, l.109, l.386; keys xie2025comparative, scalena2024dac, vogels2025ids

Claim: M34 says a decay over the target window removes most of the looping and calls it 'the one mechanism in the two series that holds without qualification' (l.927). Related work lists the three decay papers once, as schedules for 'off-topic drift and generation coherence' (l.123). It never says that two of them report the same cure.

Evidence: Xie (arXiv:2510.01246, abstract, Eq. 5, App. A) reports that constant SAE steering "often produces degenerate outputs such as repetitive single words" and introduces a per-token decay to stop it. The test includes Gemma-2-2B at layer 20, which is M34's model and layer. Xie also scores the on-target effect under decay (math accuracy), which M34 does not. Xie's repetition evidence is qualitative and from a single run. Scalena et al. (arXiv:2406.17563, Sec. 5) find that a linearly diminishing schedule keeps perplexity lower than constant steering at the same strength. IDS (vogels2025ids) adapts strength to distance from the training distribution and is not a decay schedule. Kang et al. (arXiv:2605.10664, Tables 17 and 20), uncited, find that per-token decay restores coherence only by removing most of the steered trait. The 12-09 review (M9) made the same objection to P4, and M34 still reports no on-target score after token 4.

Fix: Credit Xie and Scalena et al. where the result is stated. Describe what is new: trained free-residual edits, a plateau over the supervised window, five registered seeds, two models and a counted trigram rate. Report an on-target score beyond token 4 with and without decay. Drop 'without qualification' and 'exact token-decay cure' (l.769), since the registered criterion holds on 4 of 5 Gemma-3 seeds.

What would show this finding wrong: Xie or Scalena et al. do not propose decay against repetition or disfluency, or M34 states their priority in a passage I missed.

### L34-2. 'None of these editors constrain residual writes to pretrained SAE concept subspaces' is contradicted by an editor cited in the same paragraph

Severity critical; raised earlier, still in text. Where: M34 l.120 and l.105; P4 l.106; P3 l.108; key wang2025microedit

Claim: M34 l.120: 'None of these editors constrain residual writes to pretrained SAE concept subspaces, quantify the dark-matter generalization-fluency trade-off, or compare unfrozen block-structured UFR against matched-edge random sparsity.' The same paragraph says 'MicroEdit localizes edits to disentangled backbone neurons.'

Evidence: MicroEdit (EMNLP 2025, main.1719, pp. 33882-33896) uses a pretrained SAE. It freezes the model and the SAE encoder and trains only the decoder rows of the top-k latents. Its residual change lies in the span of the selected decoder vectors (Eq. 9), and a switch leaves out-of-scope inputs unchanged. Its neurons are SAE latents, not backbone neurons. One caveat: those decoder vectors move during training. Four uncited works are also direct precedents. SAE-SSV (arXiv:2505.16188, Sec. 3.2) trains a steering vector that is nonzero on a few latents of a frozen SAE, on Gemma-2-2B and 9B. SCAN (arXiv:2603.15226) edits selected transcoder decoder vectors over 3,000 sequential edits. CGR (arXiv:2610.17713, Eqs. 5 and 8) confines LoRA updates to the span of task-selected SAE decoder columns. SAE-Locked LoRA (arXiv:2612.31107, 18 December 2026) routes the edit gradient through selected latents and also tests a decoder-span version (Table 9). The 12-09 and 12-10 reviews flagged both 'None of these' sentences and named SAE-SSV, RILKE and SCAN. None of them is in the three bibliographies.

Fix: Delete both sentences. State the remaining difference plainly: an evolved DAG, or a span recruited per task, tested for continual forgetting under registered criteria. Correct the MicroEdit description. Cite the four works above and RILKE (arXiv:2511.20892).

What would show this finding wrong: MicroEdit writes residual changes outside the span of its selected decoder vectors.

### L34-3. Whether SAE confinement buys selectivity has been tested before with mixed results, and the draft misdescribes or omits those tests

Severity high; new. Where: M34 l.88, l.94, l.105, l.123, l.923, conclusion; P4 l.109; keys farrell2024unlearn, wang2025sspu, zhang2026saefd

Claim: The abstract opens by saying that edits confined to an SAE span 'are commonly expected to interfere less' and cites no one. Related work files Farrell et al. and SSPU under research that 'addresses off-topic drift and generation coherence'.

Evidence: Negative or null tests: (a) Farrell et al. (arXiv:2410.19278) find on gemma-2-2b-it that intervening on several SAE features has similar or larger side effects than the fine-tuning method RMU. This is the nearest precedent for M34's verdict, yet it is cited as a way to address drift. (b) O'Brien et al. (arXiv:2411.11296) find that amplifying SAE refusal features lowers benchmark scores on safe inputs. (c) Luo (arXiv:2607.10226) matches SAE and dense steering on target effect, as M34's matched-lift test does, and finds a tie on Gemma-2-9B. The SAE advantage reverses there once the dense direction is applied at the same layer or projected onto the decoder span. It survives against all-layer steering on Llama-3.1-8B and Gemma-2-27B. (d) Korznikov et al. (arXiv:2602.14111) find that SAEs with random directions match trained ones on causal editing. Positive or mixed tests: (e) SSPU (EMNLP 2025, Eq. 6) penalizes weight updates outside an SAE decoder subspace on Gemma-2-2B-it and loses retention without the penalty. (f) SAE-Locked LoRA gains 7.5 locality points over PCA coordinates. Its hard decoder-span version gains locality and loses edit success, which is M34's trade-off. (g) CGR (Table 4, CLIP) finds that soft confinement helps retention, while hard projection lowers both accuracy and retention. M34 reports no arm with random or PCA directions in place of SAE atoms.

Fix: Cite who holds the expectation (SSPU, SAE-SSV, SAE-Locked LoRA, CGR). Present the result as one entry in a mixed record and say why it may differ: eight fixed atoms, 1B to 2.6B base models, short continuations. Cite Farrell et al. for what they found. Add the random-span control, or state that it was not run.

What would show this finding wrong: A random-span or PCA-span arm already in the reported suites, or a citation for the expectation that I missed.

### L34-4. The main explanation, little forgetting because little is learned, is a known relation that the draft neither credits nor tests against its exceptions

Severity high; new. Where: M34 l.88, l.98, l.111, l.126, l.923; P3 l.114; P4 l.112; keys biderman2024lora, shuttleworth2024intruder, lin2025smf

Claim: M34's first finding is that 'Confinement to a fixed span keeps collateral low because it keeps plasticity low' (l.98). The discussion adds that 'An edit that changes little cannot interfere much' (l.923). Biderman et al. are cited only for 'a distinct forgetting regime' and a 'learn-less-forget-less profile'.

Evidence: Biderman et al. (arXiv:2405.09673, Sec. 4.3) call it trivial that a model that changes less forgets less. They pose the trade-off at equal target performance as the real question. Three uncited works report the relation. Kalajdzievski (arXiv:2401.05605) finds a strong inverse linear relation between LoRA fine-tuning performance and forgetting. PEFT-Arena (Findings of EMNLP 2026, pp. 41146-41172) measures this low-plasticity profile for VeRA and IA3, and finds that retention-oriented subspace constraints alone do not guarantee the best trade-off. SteerScope (arXiv:2610.07722) finds that efficacy and side effects rise together across 23 methods on Gemma-2-2B-it and 9B-it, with LoRA, LoReFT and SAE steering among them. The relation also has exceptions. Shuttleworth et al. (cited) report that LoRA forgets less than full fine-tuning at equal fit. SMF (cited) reports an 11% drop against 71% for LoRA at the same acquisition. Jin (arXiv:2612.02912, uncited) cuts forgetting ninefold at unchanged accuracy by removing the principal subspace of general-text inputs from the update. Removing a random subspace of the same size does not reduce it.

Fix: Credit the relation to Biderman et al. and Kalajdzievski, and call the fixed-span result an instance of it. Lead with the comparison Biderman et al. call nontrivial, which is Suite C1: recruited spans against adapters at similar current-task accuracy. Discuss SMF and Jin as cases where the location of the update matters more than its size.

What would show this finding wrong: A passage in M34 that credits this relation for its own result, or evidence that the fixed-span graft forgets less than the relation predicts at its accuracy.

### L34-5. The WISE, GRACE and LoReFT baselines are not the published methods, and the gated LoRA method the draft cites is not run

Severity high; raised earlier, still in text. Where: M34 l.417, l.651, l.717, l.770, l.832, l.923 and the Suite C1 and C2 tables; P4 l.271; keys wang2024wise, hartvigsen2023grace, wu2024reft, wang2023olora, yu2024melo

Claim: The text calls the arms 'layer-inserted GRACE' and 'layer-inserted WISE' and reports beating WISE by 13.2 points with 71 times lower forgetting KL. The abstract credits recruited spans with 27 to 29 times lower forgetting KL than O-LoRA.

Evidence: WISE (arXiv:2405.14768) copies the pretrained feed-forward value matrix of one layer, trains it with a margin routing loss and reports locality of 1.00 after 3,000 edits. The repository class (plasticity/baselines_p4.py:391) is a randomly initialized 64-unit bottleneck added to the residual, with a prototype router and no routing loss. GRACE (arXiv:2211.11031) stores one key per edit and replaces the layer output. The repository version (baselines_p4.py:56, grace_num_subkeys: 1) stores one centroid per task and adds a capped vector. LoReFT (arXiv:2404.03592) intervenes at chosen prefix and suffix positions of the prompt in tuned layers. Here it acts at one layer on every content token, generated tokens included (grafting/tail_runner.py:917), and is then reported as looping. In the O-LoRA paper, O-LoRA scores 75.8 against 43.7 for one LoRA trained in sequence. M34 l.651 finds no gain in backward transfer and does not comment on the gap. The LoRA, O-LoRA and LoReFT arms are always on, while the graft is router-gated with a separate module per task. MELO (arXiv:2312.11795), cited at l.120, is that design for LoRA and is not run. The gated free-residual arm has no SAE constraint and already sits 5.6 and 12.1 times below O-LoRA (0.138 and 0.113 nats). The gate and the isolation therefore explain much of the 27 to 29. The 12-09 review raised fidelity (M11) and routing (M4). The tight-versus-loose GRACE trade-off at l.832 is also already in the GRACE paper's radius results.

Fix: Rename the arms as WISE-style and GRACE-style controls, or run the published code. Give LoReFT its published positions. Add router-gated per-task LoRA (MELO) and LoReFT arms; routed versions already exist in the code. Restate the 27 to 29 as router plus span, and print the 4.9 and 2.4 ratios against the gated free-residual arm beside it.

What would show this finding wrong: A fidelity run in which the in-house arms reproduce the papers' own numbers, or a gated LoRA arm that still forgets about 27 times more than the SAE graft.

### L34-6. The structural comparison omits the parameter-isolation literature and recent results on random masks and on forgetting under evolution

Severity high; new. Where: M34 l.114, l.126, l.887-889, l.925; P4 l.112; P3 l.117

Claim: Suite C3 asks whether block-structured masks retain more than random masks of equal density. Both series ask whether evolved or factored structure forgets less. Related work motivates this with NEAT, modularity and UFR papers only.

Evidence: The three bibliographies hold no entry for PackNet (arXiv:1711.05769), HAT (arXiv:1801.01423), context-dependent gating (arXiv:1802.01569), SupSup (arXiv:2006.14769) or progressive networks. The first four prevent forgetting by giving each task its own weights, units or subnetwork, which is what block-structured sharing does. For LoRA, LoRI (arXiv:2504.07448) uses task-specific sparse masks to reduce forgetting. Sun et al. (arXiv:2610.12744) compare an attribution mask with a density-matched random mask inside LoRA over seven seeds. The random mask forgets less by loss, and the accuracy result is inconclusive. That matches both M34's negative conclusion and its disagreement between metrics. On evolution, Abdi et al. (ACL 2026 short papers, arXiv:2601.20861) find more forgetting of earlier tasks under evolution strategies than under GRPO. Hoy et al. (arXiv:2604.01499) find broader off-task drift. Schweighofer et al. (arXiv:2605.30148) trace the drift to a random walk in weakly constrained directions. M34 cites the evolution-strategy scaling papers (qiu2026es, sarkar2025eggroll) and none of these three.

Fix: Add a paragraph on parameter isolation, and say that C3 compares isolation by design with chance overlap. Cite Sun et al. and the three evolution-strategy papers as independent evidence for the negative result.

What would show this finding wrong: An isolation or evolution-forgetting reference already in the bibliographies under a name my search missed.

### L34-7. 'Dark matter' is not used in the sense of Engels et al., and two sentences attribute to them findings they did not make

Severity high; raised earlier, still in text. Where: M34 l.108, l.123, l.333-343, l.769-770, l.927; P3 l.111; P4 l.80, l.109, l.386; key engels2024darkmatter

Claim: M34 cites Engels et al. for 'an irreducible nonlinear dark-matter cross-entropy tax' (l.108). It also cites them for 'a nonlinearly structured complement outside the learned dictionary' (l.123). M34 l.336 then gives the name to the part of an edit orthogonal to 256 chosen atoms.

Evidence: Engels et al. (arXiv:2410.14670) define dark matter as the SAE's reconstruction error on model activations. About half of the error vector and over 90% of its norm are linearly predictable from the activation. Two methods reduce the nonlinear part, and that part raises loss only in proportion to its size. They say nothing about the complement of a selected set of atoms. The dictionaries here have 16k or 32k atoms in 1,152 or 2,304 dimensions, so the full dictionary can be expected to span the space. 'Outside the SAE dictionary' (P4 l.80) therefore does not describe what is measured. M34 l.927 now concedes that the 73 to 85% share is close to what a random direction gives.

Fix: Call the edit component outside the 256 atoms off-span energy. Keep 'dark matter' for the reconstruction-error ratio in l.770. Delete 'irreducible' and 'complement', and write that part of the SAE error is not linearly predictable.

What would show this finding wrong: A passage in Engels et al. that defines dark matter by an orthogonal complement or shows the nonlinear part cannot be reduced.

### L34-8. WISE is said to decay over long horizons, but the cited study does not test it

Severity medium; new. Where: M34 l.111; P3 l.114; keys wang2024wise, suresh2026alphaedit, liu2026alphaeditplus

Claim: 'Even dual-memory [WISE] and null-space projection [AlphaEdit] decay over long horizons on general reasoning and benign refusal' (cited to suresh2026alphaedit) 'and under conflicting edits' (cited to liu2026alphaeditplus).

Evidence: Suresh and Hariharan (arXiv:2606.26783, all 21 pages read) test AlphaEdit only. They neither run nor cite WISE. AlphaEdit is stable to about 3,000 edits, degrades after about 5,000, and fails on Gemma-2-2B. The extracts of AlphaEdit+ I could open (Findings of ACL 2026, pp. 14809-14835) show no WISE result. A weaker claim does have a source: in MicroEdit's lifelong comparison, WISE falls from 0.64 at 3,000 edits to 0.61 at 5,000.

Fix: Drop WISE from the sentence, or cite the MicroEdit comparison for the small drop. Give the edit counts for AlphaEdit. Mention its failure on Gemma-2-2B, since that model is used here.

What would show this finding wrong: A WISE evaluation in the full text of either cited paper.

### L34-9. Two continual-LoRA attributions are wrong: InfLoRA does not grow with the number of tasks, and N-LoRA argues against orthogonality

Severity medium; new. Where: M34 l.111, l.126; P3 l.114; P4 l.112; keys liang2024inflora, yang2025nlora, wang2023olora

Claim: 'O-LoRA and InfLoRA incur linear O(T) adapter growth' (l.111). 'Continual LoRA methods mitigate parameter collision [N-LoRA] via orthogonal task subspaces [O-LoRA, InfLoRA]' (l.126).

Evidence: InfLoRA (arXiv:2404.00228, Sec. 3.3) merges each finished branch into the weights, so the added parameters equal one branch at every task. O-LoRA (arXiv:2310.14152) keeps past subspaces during training, so linear growth is fair for it there, although the adapters can be merged afterward. N-LoRA (arXiv:2410.10179) argues the reverse of l.126. Orthogonal subspaces still leave parameter collisions, and an l1 sparsity penalty removes them. It shows that the collision rate falls quadratically with sparsity and reports 78.8 against 75.8 for O-LoRA. That is prior evidence on the density question of Suite C3.

Fix: Remove InfLoRA from the growth claim. Rewrite l.126 so that N-LoRA stands for sparsity as an alternative to orthogonality. Cite its collision result in the discussion of Suite C3.

What would show this finding wrong: A statement in InfLoRA that branches are kept separate at inference, or in N-LoRA that orthogonality removes collisions.

### L34-10. SAILS initializes LoRA in an SAE subspace; it does not constrain the updates to it

Severity medium; raised earlier, still in text. Where: M34 l.108, l.123; P3 l.111; P4 l.109; key wang2025sails

Claim: 'SAILS constrains static LoRA safety updates to an SAE subspace' (M34 l.108).

Evidence: SAILS (ACL 2026 long papers, pp. 4703-4721) uses SAE decoder directions to initialize the LoRA up-projection, and its main experiments add no constraint during training. In its ablation on Gemma-2-2B, adding a subspace loss lowers safety from 96.8% to 95.2%. The loss without the initialization gives 90.4%, against 87.6% for plain LoRA. CGR (arXiv:2610.17713, Table 4) finds that SAE initialization alone does not improve retention.

Fix: Write that SAILS initializes LoRA in an SAE subspace. Report its constraint ablation, because it bears directly on this paper's question.

What would show this finding wrong: A main SAILS experiment in which the update is projected or penalized throughout training.

### L34-11. The intruder-dimension figures use two statistics for the two models, omit the parameters of the measure and mislabel one of them

Severity medium; new. Where: M34 l.549, l.582, l.651; P3 l.91, l.443, l.476, l.545; P4 l.87; key shuttleworth2024intruder

Claim: 'Shuttleworth intruder dimensions of 0.94 (mean count, Gemma-3-1B) and 24.0% (fractional mass, Gemma-2-2B); LoRA-qv reaches 1.11 and 27.0%' (l.651).

Evidence: Shuttleworth et al. (arXiv:2410.21228, Alg. 1) sum over all adapted matrices. They count the top k adapted singular vectors whose cosine with every original one is below a threshold epsilon. Their main results use k = 10 and sweep epsilon. The manuscripts give neither value. The code uses k = 8 and epsilon = 0.5 (grafting/benchmark_suites.py:1847). It averages the count per matrix on Gemma-3 (scripts/run_p3_suite_b_gemma3.py:1525) and divides that count by 8 on Gemma-2 (scripts/run_p3_suite_b_gemma2.py:1590). The Gemma-2 figure is thus a share of counted vectors, and no singular-value mass enters it. In common units the Gemma-2 values are about 1.9 and 2.2 per matrix, twice the Gemma-3 values. Shuttleworth et al. did not test O-LoRA, although P3 l.91 and P4 l.87 cite them for it.

Fix: Report one statistic for both models with k, epsilon and a sweep. Replace 'mass' with 'share of the top eight vectors'. Say that applying the measure to O-LoRA is new here.

What would show this finding wrong: A singular-value weighting in the Gemma-2 script, or k and epsilon stated in a passage I missed.

### L34-12. Ashley et al. is a small-network study whose ranking of optimizers depends on the metric, and it advises against the momentum used in Suite C3

Severity medium; new. Where: M34 l.111, l.126, l.889; P3 l.114; P4 l.112; key ashley2021adam

Claim: 'Adam frequently exacerbates forgetting relative to vanilla SGD' (l.111), and the same statement again at l.126.

Evidence: Ashley et al. (arXiv:2102.07686) train shallow networks on MNIST, Fashion-MNIST, Mountain Car and Acrobot. A main result of theirs is that the ranking of optimizers depends on the forgetting metric. Vanilla SGD is worst on one Mountain Car measure. Momentum increases forgetting, so they recommend SGD without it. The 'SGD' arm of Suite C3 is momentum SGD. M34's own two metrics also disagree in that suite. Under Adam on Gemma-3, the block-structured bank has higher forgetting KL (5.21 against 3.58) and higher retained accuracy (21.4% against 15.4%). For LoRA on language models, Jin (arXiv:2612.02912) compares forgetting across optimizers and is not cited.

Fix: Limit the sentence to small networks and say that the ranking depends on the metric. State in C3 that the arm uses momentum. Add Jin for LoRA.

What would show this finding wrong: A result in Ashley et al. that ranks Adam worse than SGD across all of their metrics and settings.

### L34-13. 'Subsequent diagnoses traced these failures to four causes' is wrong on dates and on subject

Severity medium; new. Where: M34 l.105, l.123; P3 l.108; P4 l.109; keys tan2024reliability, mayne2024sae, chalnev2024saets

Claim: M34 says AxBench showed that static SAE clamping trails simpler methods, and that 'Subsequent diagnoses traced these failures to four causes'. One of the causes is 'pervasive per-prompt anti-steerability reversals', cited to Tan et al.

Evidence: AxBench appeared in January 2025 (arXiv:2501.17148). Three of the four works came first: Tan et al. in July 2024 (arXiv:2407.12404), and Chalnev et al. and Mayne et al. in November 2024 (arXiv:2411.02193, arXiv:2411.08790). Tan et al. steer with contrastive mean-difference vectors and use no SAE. Their reversals are therefore a weakness of the mean-difference family that AxBench found better than SAE clamping. Mayne et al. explain why passing a steering vector through an SAE encoder gives a misleading decomposition, which is not a result about clamping. Only Arad et al. (May 2025) follows AxBench and concerns the choice of SAE feature.

Fix: Write that earlier and later work found related problems, and give each paper its own subject. Use Tan et al. as a caution about the CAA baseline in Suites A and B.

What would show this finding wrong: An SAE steering experiment in Tan et al., or a first version of AxBench dated before July 2024.

### L34-14. P4 still attributes to P3 figures that P3 no longer reports

Severity medium; raised earlier, still in text. Where: P4 l.80, l.87; key dennis2026graft

Claim: P4 describes its companion's result as a '37-51 parameter' graft, forgetting '681x-3,672x' below continual PEFT, and a '25.3%-26.1%' accuracy ceiling.

Evidence: None of these figures appears in P3 now. P3 reports 69-80 active parameters, 736x-2,900x and 22.1%-24.5% (l.84, l.545, l.577-578). The 12-09 review named both P4 lines. M34 does not carry the old figures.

Fix: Replace the figures with P3's current ones, or retire P4 in favor of M34.

What would show this finding wrong: The old figures present in the current P3 source.

### L34-15. Several secondary citations are attached to statements their sources do not make

Severity medium; new. Where: M34 l.105, l.108, l.120, l.123; P3 l.108, l.111; P4 l.106, l.109; keys dunefsky2024transcoders, houlsby2019adapters, deng2025unke, flovik2025salve, abdullaev2026chars, sun2025hypersteer, harkness2026input, zhao2025adasteer, sun2026steer2edit

Claim: The related-work paragraphs group these papers under one-clause descriptions that do not fit all of them.

Evidence: (1) l.108 has transcoders replacing residual states. Dunefsky et al. (arXiv:2406.11944) train them to stand in for an MLP sublayer. (2) l.108 calls Houlsby adapters parallel side modules. They are inserted in series, as the ReFT paper's own survey says. (3) l.120 says UnKE modifies feed-forward weights. It edits a whole block, attention included. (4) l.123 lists SALVE under generation coherence. It studies the image classifiers ResNet-18 and ViT-B/16. (5) l.105 says CHaRS, HyperSteer and Harkness et al. reduce off-topic drift. They target steering efficacy across inputs. (6) l.105 describes AdaSteer as logistic safety gates. It learns steering coefficients by logistic regression. (7) l.105 cites Steer2Edit (arXiv:2602.09870, NeurIPS 2026) only for permanent redistribution. It compares methods at matched downstream performance, which is a precedent for the matched-lift design.

Fix: Correct each clause and group the papers by what they report. Credit Steer2Edit, together with Luo (arXiv:2607.10226), where the matched-lift protocol is introduced.

What would show this finding wrong: The described behavior stated in the source paper for any item. Each item stands or falls alone.

### L34-16. Bibliography: one wrong year, five stale venues and inconsistent entry types

Severity low; new. Where: references.bib of P3, P4 and M34

Claim: Several entries carry an old venue, a wrong year or the wrong type.

Evidence: (1) engels2024darkmatter gives 2024; the TMLR list gives March 2025. (2) wang2025sails is now ACL 2026, pp. 4703-4721. (3) shuttleworth2024intruder is now NeurIPS 2025. (4) wang2025sspu is now EMNLP 2025, pp. 26530-26546. (5) vogels2025ids is now LREC 2026, pp. 2076-2089. (6) farrell2024unlearn appeared at the NeurIPS 2024 Safe Generative AI workshop. (7) bussmann2025matryoshka is ICML 2025 in P4 and an arXiv preprint in P3 and M34. (8) wang2024wise has pages only in P4. (9) Conference papers are typed as @article: gupta2025encore, liu2026rethinking, gao2024scaling, dinh2026graft. (10) dohare2024plasticity lacks volume and pages (Nature 632, 768-774). (11) Twenty cited M34 entries abbreviate first names while the rest spell them out. (12) The M34 file holds two uncited entries, dennis2026graft and bussmann2024batchtopk.

Fix: Update the entries in one pass and keep a single shared references file for the three papers.

What would show this finding wrong: The publisher or proceedings page for any item shows the current entry to be right.

### L34. Citation entries confirmed against a primary record

`abdullaev2026chars`, `aparin2026anglenorm`, `ashley2021adam`, `biderman2024lora`, `chalnev2024saets`, `che2026bispace`, `chen2024recipe`, `chen2026januslora`, `cohen2024rippleedits`, `dang2026selective`, `deng2025unke`, `dinh2026graft`, `dohare2024plasticity`, `dunefsky2024transcoders`, `fang2025alphaedit`, `flovik2025salve`, `fort2023scaling`, `gao2024scaling`, `gu2024harm`, `gu2026ultraedit`, `gupta2024forgetting`, `gupta2025encore`, `harkness2026input`, `hartvigsen2023grace`, `houlsby2019adapters`, `hu2022lora`, `huang2023tpatcher`, `jiang2025anyedit`, `lee2025cast`, `li2023iti`, `li2025fairsteer`, `liang2024inflora`, `lin2025smf`, `liu2026alphaeditplus`, `liu2026codelora`, `liu2026rethinking`, `luo2026core`, `mayne2024sae`, `meng2022rome`, `meng2023memit`, `mitchell2022mend`, `mitchell2022serac`, `morise2026info`, `muhamed2025decoding`, `panickssery2024caa`, `pfeiffer2021adapterfusion`, `qiao2026mbf`, `qiu2026es`, `sah2026cpu`, `sarkar2025eggroll`, `scalena2024dac`, `shai2026factored`, `sun2025hypersteer`, `sun2025transformer2`, `sun2026steer2edit`, `suresh2026alphaedit`, `tan2024reliability`, `turner2023actadd`, `wang2023olora`, `wang2024wise`, `wang2025microedit`, `ward2026graft`, `wu2024reft`, `wu2025sdlora`, `wurgaft2026manifold`, `xie2025comparative`, `yang2024butterfly`, `yang2025nlora`, `yu2024melo`, `zhang2020sidetuning`, `zhang2026saefd`, `zhao2025adasteer`, `zhong2023mquake`, `zou2023repe`.

### L34. Earlier errors now fixed

- shai2026factored: the first name is corrected to Loren, and the text now limits the result to transformers trained on synthetic processes.
- aparin2026anglenorm: the first name is corrected to Georgii.
- gupta2025encore: the author name is corrected to Maochuan.
- engels2024darkmatter: the entry now has one consistent form in all files (its year is still wrong, see the bibliography finding).
- sun2025transformer2: the text now says the expert vectors are trained by reinforcement learning.
- qiao2026mbf: the earlier doubt is withdrawn; the record resolves and the description is correct.
- dinh2026graft: the identifier resolves (v1 of 14 October 2026), and the arXiv page lists acceptance at ALTA 2026.
- The withdrawn P3 figures (37-51 parameters, 681x-3,672x, 25.3%-26.1%) are gone from P3 and M34. They remain in P4.

### L34. Not checked

- dennis2026graft and dennis2026llm: the author's own companion drafts. I ran no search, so that no project details left the machine.
- The 38 dB cutoff: it does not occur in P3, P4 or M34. It appears only in P1 and P2, so it is outside this scope.
- liu2026alphaeditplus: only extracts were readable. The absence of a WISE evaluation in its full text is not confirmed.
- Venue fields of older entries whose arXiv page shows no venue. I matched authors, title and identifier only for li2023iti, panickssery2024caa, tan2024reliability, lee2025cast, houlsby2019adapters, zhang2020sidetuning, dunefsky2024transcoders, hu2022lora, meng2023memit, gu2024harm, mitchell2022mend, mitchell2022serac, huang2023tpatcher, zhong2023mquake, cohen2024rippleedits, yu2024melo, chen2024recipe, gao2024scaling and mayne2024sae.
- Recommended references read only in part. Abstract or search extract only: PackNet, HAT, SupSup, context-dependent gating, LoRI, Kalajdzievski, O'Brien et al., Korznikov et al., Sun et al., Abdi et al., Hoy et al., RILKE, Jin. Abstract plus part of the text: PEFT-Arena, SteerScope, Schweighofer et al., SCAN, CGR, Luo.
- SAE-Locked LoRA (arXiv:2612.31107): I read the main text but not the appendices. Its ICLR 2027 acceptance comes from the arXiv comments field only.
- Progressive networks: not opened. I report only that no such entry is in the three bibliographies.
- Whether the in-house WISE, GRACE and LoReFT arms reproduce published numbers. That needs runs, which were not allowed. The comparison rests on reading the code and the papers.
- Table values in the manuscripts were taken as printed. I computed only the ratios quoted in the baselines finding and the unit conversion in the intruder finding.
- Novelty of the evolved DAG inside an SAE span: I found no earlier work through Exa and Lacuna searches. A failed search does not prove novelty.
- Keys that P1 and P2 also cite were left to the other reviewer, except engels2024darkmatter and the date of AxBench (wu2025axbench).

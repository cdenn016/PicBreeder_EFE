# Peer review of the five Picbreeder manuscripts, 2026-12-21

This review covers Paper 1 (`efe_picbreeder`), Paper 2 (`llm_efe_picbreeder`), Paper 3 (`ufr_adapter_grafting`), Paper 4 (`p4_plasticity_frontier`) and the merged draft of Papers 3 and 4 (`sae_span_grafting`), all in the vault under `manuscripts/`. Ten reviewers worked independently: eight on evidence, mathematics, consistency and framing, and two on the literature. They returned 143 findings, which are kept in full in [peer-review_2026-12-21_reviewer-reports.md](peer-review_2026-12-21_reviewer-reports.md). This file orders and condenses them. Codes such as P2-E-1 point to the full text.

"Checked" means that I recomputed the finding from the stored files or read it in the code myself. Everything else rests on one reviewer's evidence, or on two where two codes are given. No adjudication was run. No model was trained and no experiment was rerun.

Paper 1 was edited during this review (see the section on the 38 dB cutoff). Its line numbers below refer to the version before that edit, vault commit 91785d8. They are still right up to line 467; from there to line 843 they are two or three too high, and from line 849 they are 40 too low.

## Status after the corrections (2026-12-22)

Everything outside this section is the review as it was written. The author asked for all corrections on the day of the review. This is what was done with the ten that matter most.

| # | Done |
|---|---|
| 1 | Paper 2 reports forgetting at fixed steps and at equal adaptation side by side; no advantage is claimed |
| 2 | The merged abstract states the block-mask result and says that the blocks were assigned by hand |
| 3 | The ratio of 21 to 35 is printed beside the share of the first gain that is kept (7 and 36%) and the seeds on which the graft ends as the identity |
| 4 | Track 3 is reported from the rerun of 15 December |
| 5 | The comparison of selectors is reported with the elite copies barred; nearest-neighbor novelty is ahead in spacing |
| 6 | The registered size (256 atoms) is reported on both models: 6.2 and 28.9 times below an O-LoRA trained for as many steps, 4.5 and 14.1 times below the tuned O-LoRA that the plan had named |
| 7 | Rates of return are compared in DINOv2 space (23.8 against 0.01%), and the ablation is given with repeated rows removed (spacing 1.29 times, not 11) |
| 8 | Every registered refutation clause of Paper 2 is scored in one table |
| 9 | The arms carry names that say what they are |
| 10 | The seven false statements are restated or removed; the statements as they now stand have numerical checks in the repository |

The four smaller and three larger runs named under "What to do first" have not been made, since each needs the author's go-ahead. Code for all but two of them exists or was completed on 21 December: the score ablation with copies barred (`--bar-elite-copies`), the radius-only arm with its gain scaled, the random subspace, and the routed adapters. A label-free static steering arm and a random sparse arm for Track 1 still have to be written. The findings that need new data are carried over, with designs and costs, into `docs/hypotheses_2026-12-21.md`.

On 22 December the corrected texts were read once more against the stored results, against each other and as a referee would read them, and the proposed experiments were attacked by three critics. The changes that matter most, all of them installed:

- **Merged draft, 64 atoms.** The one comparison that favors confinement was made after equal steps. Over all arms of the suite the change on untouched skills follows the fit to the training data, confined or not (new Figure 7), and the unconfined edit was fitted far more closely. The seeds share prompts, atoms and router keys, so the units are the tasks, of which five contribute: a factor of 4.3 with an interval from 1.5 to 12.5 (p = 0.0625).
- **Merged draft, evolved wiring.** After one further edit the evolved graft keeps more of its first gain than the random mask (+0.14 of it under Adam, p = 0.15; +0.12 under SGD, p = 0.012, Holm 0.035). A version of this sentence written earlier on the same day used superseded Gemma-2-2B runs and gave larger values. The mask trains twice as many parameters, so nothing is credited to evolution.
- **Paper 2, H4.** Refuted on two teachers by its own clauses as scored, and on all three if the row of the plan's milestone table is counted. The author should confirm that this row was meant as a condition for refutation.
- **Paper 1.** The rewired networks that had been run under the published forgetting test are reported; statements that the proxies "do not identify" the Picbreeder networks were weakened to "have not been shown to", since three networks give the test 14% power; the effect of the score on the breadth of the archive is confirmed in CLIP space (1.22 times, 9/10 seeds).
- **Code.** Two controls that no run had used were wrong and are fixed (`docs/stage2-decisions_2026-12-09.md`). `scripts/recompute_text_numbers_2026_12_22.py` recomputes the numbers added on that day.

The results behind all three papers, about 32 GB in `outputs/paper1` and 80 MB in `llm_efe_picbreeder/outputs`, are not under version control, and this repository's working copy is the only one that these checks saw.

## Verdict

| Manuscript | Recommendation | What stands | What does not |
|---|---|---|---|
| Paper 1 | Major revision | Fewer returns and wider archives than two neural ensembles and pixel surprisal; several null results, reported as such; random sparse graphs differ from gradient-trained twins on every seed | The spacing headline, "memory" as the distinguishing property, the collapse story, and the reading of the signature |
| Paper 2 | Reject in its present form | Lossless ports; sparse evolved networks have fewer novel maps than dense twins; more revisits under online whitening; the breadth leads of the raw observer and of flat branching | The forgetting advantage, the Track 3 headline, the "Deepity Cure", and four of five hypotheses |
| Merged draft | Major revision | The five fixed-span refutations; on Gemma-2-2B recruited atoms end above O-LoRA as run on all six tasks | Three abstract sentences, the forgetting ratios, and the token-decay "mechanism" |
| Papers 3 and 4 | Retire once the merged draft is corrected | | They carry the same errors and conflict with each other |

The tables are accurate almost everywhere. The reviewers matched well over a thousand printed cells to stored files and found one wrong win count and a handful of last-digit slips. The faults lie in what is compared, in what is left out, and in sentences that later controls have overturned.

Ten corrections matter most, in this order.

1. Paper 2's forgetting advantage disappears when networks are compared at equal adaptation. The control sits in the paper's own ten-seed run and is not mentioned. (Checked.)
2. The merged abstract denies a topology effect that its own Suite C3 shows on every seed. (Checked.)
3. The sparse graft of Paper 3 "forgets 20 to 35 times less" because it loses its first skill and then switches itself off. (Checked.)
4. Paper 2's Track 3 headline ratios were superseded by the corrected rerun of 2026-12-15. (Checked.)
5. Paper 1's spacing headline counts exact duplicates, and nearest-neighbor novelty wins the clone-free comparison. (Checked; raised on 2026-12-20.)
6. "27 to 29 times lower forgetting" uses a different span size on each model, chosen on test accuracy. (Checked.)
7. In Paper 1, "collapse" without the score is mostly re-selection of unmutated elites, and the 80.5% revisit rate of the fixed goal is a property of CLIP space. (Checked.)
8. Four registered hypotheses of Paper 2 meet a refutation clause, while the paper calls the outcome mixed.
9. Two comparators in Paper 3 are misdescribed: the "soft prompt" is a residual-stream MLP, and static steering is told the true skill of every prompt. (Checked.)
10. Seven numbered results in Papers 2 to 4 are false as stated.

## The 38 dB cutoff

Your doubt was justified. The number began on 2026-12-02 as a restart target in `run_kumar_alignment.py`, entered the Paper 2 plan as one of several alternatives, and became a requirement on 2026-12-09. No document gives a reason for it, and the literature reviewer found no paper that sets such a bar (L12-4). Dense twins of the published skull and butterfly reach R² above 0.994 at 34 to 37 dB, so 38 dB would reject two of the three networks on which this line of work rests.

It does not drive the novel-map result, as the table shows. What cost data was the companion condition R² ≥ 0.99: training stops near 42 dB, and on an image of low variance that comes before R² = 0.99.

| Every twin must reach | Ten heroes: gap per live unit | RFF-BLR genomes: gap per structural unit | Random networks: gap per structural unit |
|---|---|---|---|
| no limit | −0.19, 9/10, p = 0.004 | −0.31, 10/10, p = 0.002 | −0.31, 10/10, p = 0.002 |
| R² ≥ 0.95 | −0.19, 7/8, p = 0.016 | −0.31, 10/10, p = 0.002 | −0.34, 10/10, p = 0.002 |
| R² ≥ 0.99 | −0.24, 4/4, p = 0.125 | −0.25, 6/6, p = 0.031 | −0.35, 10/10, p = 0.002 |
| R² ≥ 0.99 and 38 dB (old rule) | −0.24, 4/4, p = 0.125 | −0.24, 5/5, p = 0.063 | −0.37, 10/10, p = 0.002 |

R² is also a weak test of whether a twin draws the same picture. On seed 5501 the stripes carry about 1% of the image's variance, and the twins, at R² of 0.988 and 0.986, account for 8% and 1% of them. A lower limit is therefore reasonable only as a screen against failed fits.

As decided, Paper 1 now reports all ten heroes and all three objects with no limit and shows the fit beside them. It uses R² ≥ 0.95 as a floor for the selector and random-network comparisons, some of whose twins fail outright, and it repeats the comparisons over six limits in a new appendix section. The change is disclosed as post hoc. The rewrite also corrects two errors in the replaced passages: 0.562 had been called a fraction of live units (that value is 0.620), and the restart target of the hero twins was 38 dB and not 40. Two results moved. RFF-BLR genomes now differ from their twins on 10/10 seeds instead of 5/5. The same genomes also drift farther in DINOv2 space than their twins after fine-tuning (0.32 against 0.16, p = 0.016), which counts against the forgetting hypothesis and is now in the text. The claim that random networks show the signature "at least as strongly" became "on every seed", because ten seeds do not rank the two groups: the gap per structural unit is larger for random networks (p = 0.43) and the gap in counts is larger for evolved ones (p = 0.055).

Three things remain open. Paper 2 still requires both bars in code and says "or" in line 298; its two language-model results keep their direction at every cutoff, while its torus forgetting ratio of 9.0 rests on a twin at 12.3 dB and falls to 2.2 without that seed (P2-T-10, C-10). Paper 1's trainer still stops near 42 dB whatever R² is; Paper 2's trainer already waits for both. The cyclic fine-tuning test of today was registered under the old rule and stays as it is; under R² ≥ 0.95 it would admit all three Picbreeder genomes instead of one (the graph forgets less on 3/3) and six heroes instead of five (4/6, p = 0.59), so its verdict would not change.

## Paper 1

The numbers in the tables reproduce. The controls of 2026-12-20 and 2026-12-21 are not in the manuscript, and they contradict much of its text. P1-E-1 and P1-E-2 list the affected sentences with replacements.

**P1.1. Spacing (lines 75, 91, 312, 899 to 900; checked).** The factors of 12 and 10 count exact copies at the log(1e-6) floor of the metric. With unmutated elites barred, the selector's spacing is 1.59 times that of pixel surprisal, 1.22 and 1.05 times that of the two ensembles, and 0.95 times that of nearest-neighbor novelty, which wins on 10/10 seeds. The statement that the replay ensemble spaces more evenly reverses (10/10), and the lead of the exact Gaussian process shrinks to 1.2% (Holm p = 0.055).

**P1.2. Memory (lines 75, 310, 314, 508; checked).** The abstract says the selector revisits less than six other selectors. Its table gives the exact Gaussian process one revisit against four, and nearest-neighbor novelty seven (p = 0.25). An exact archive is enough to explain few returns, so the property belongs to any score that keeps one.

**P1.3. The fixed goal's 80.5% revisit rate (lines 330, 810; new, checked).** This rate is measured in CLIP space and compared with zero in DINOv2 space. In CLIP space the broad search also revisits 72.3% of the time. The valid contrast is the one in DINOv2 space, 23.8% against 0.01%.

**P1.4. The collapse without the score (lines 75, 356, 381, 508; new, checked).** Of the 2,899 late returns, 2,801 also have a near copy among the winners of the generation just before, and 2,350 are exact copies. These images never left. Elites carry over unmutated, and a score that does not fall selects them again. With duplicate rows removed, the spacing ratio falls from 11.2 to 1.29 and the loss of archive rank from 34% to 25%. A rerun of both arms with copies barred would settle the size; the stored run times put it at about 1.5 hours.

**P1.5. What the score costs (lines 339 to 381; new, checked).** The text says the score does one thing. The summary file holds four objectness means that favor the arm without it, and none is reported. The margin on held-out views is 0.0154 without the score and 0.0132 with it (9/10, p = 0.010), and the share of the final population with a positive margin is 24.6% against 8.3% (10/10, p = 0.002).

**P1.6. The held-out critic (lines 683, 433; new).** The mean held-out margin of the refined images is negative for all five stones, so the hardest negative prompt describes them better than their own concept does. Only 12 of 50 bursts end positive. The text reports the improvement and leaves out the sign. Scoring the released skull, butterfly and apple with the same critic would show whether its zero means anything (P1-E-5).

**P1.7. The meaning of the signature (lines 75, 443, 484, 502, 508).** The two proxies do not identify the released Picbreeder genomes, which sit within the range of rewirings of their own parts. The comparison with random graphs is thus a result about the proxies and says nothing about selection. The conclusion also conflicts with sources the paper cites or omits, and the reader is not told: Kumar et al. suggest in section 6.2 that open-ended search matters more than NEAT, and Huizinga, Stanley and Clune (2018) found 9,585 Picbreeder genomes more modular than size-matched random graphs, with small effects (L12-3). Most of the ratio of novel maps, 0.127, follows the ratio of units, 0.20.

**P1.8. The second factorial (lines 496 to 502; new).** Cells are matched on hidden nodes and not on connections (72 against 88). The random level that is quoted is the lowest of three stored cells. A significant secondary result, lower held-out error for RFF-BLR genomes than for drift genomes (9/10, p = 0.006), is missing. The registered verdict was "unresolved", while the abstract states the conclusion reserved for a hypothesis that failed (P1-E-8).

**P1.9. Two unreported controls (lines 849 to 852; new).** The stored sweeps include the hero's graph with random weights, and the evolved weights do not beat it on straightness (8/10, p = 0.19) or jitter (4/10, p = 0.69). Against the sparse twin, the symmetry difference is null (p = 0.74) (P1-E-11).

**P1.10. Cross-concept cascades (lines 420, 437; new).** The count of 35.6 niches measures ancestry. When those leaders were born, 97.2% of the population already descended from a burst (P1-E-10).

**P1.11. Names.** Baseline B is Lehman and Stanley's novelty search with k = 15; ASAL scores the single nearest neighbor and never drew CPPN images (L12-6). The title names expected free energy, which line 221 says the selector does not minimize; when a selector was built on it, it collapsed on 10/10 seeds. What the paper says distinguishes its selector is shared with BEACON and with Kirschner and Krause (2018) (L12-5).

Slips: line 314 quotes KoLeo −2.809 where the table has −3.135, and "tie for fifth" should be fourth and fifth; line 383 quotes p = 0.010 where the table has 0.008, and says that every admitted genome survives where the table has 99.88% (checked). P1-E-13 and P1-E-14 list eleven more.

## Paper 2

**P2.1. Forgetting at equal adaptation (lines 84, 359 to 376, 652, 660, 663; new, checked).** The abstract reports 2.29 to 3.82 times less forgetting than dense twins. The evolved networks also leave more of the edit undone. The ten-seed run compared networks after equal removal of the edit error, and there the ratio lies between 0.81 and 1.21 on both language-model teachers (smallest p = 0.16). At equal adaptation the Fixed-Goal networks forget about half as much as the EFE networks on Gemma-3 (0/7, p = 0.016 at 75%). The words "matched adaptation" do not occur in the manuscript. Two reviewers found this independently.

**P2.2. Track 3 (lines 84, 530 to 576, 663; checked).** The rerun with corrected code exists in `outputs/paper2/phase7_shared_bridge_u1u2_rerun`. The single-edit forgetting ratios of 12.0, 17.8 and 27.6 become 2.6 (3/5), 0.99 (3/5) and 1.6 (4/5), and 8 of 12 gates pass. The text, edited four days later, says the direction of the correction is unknown. The arm itself is a supervised regression on the teacher's outputs with a novelty weight that falls from 0.25 to 0.02 (P2-T-4).

**P2.3. Registered verdicts (lines 84, 97, 642 to 653).** H1, H2 and H3 meet a refutation clause, H4 meets one on Gemma-3 at ten seeds (checked), and H5 is refuted or untested depending on how its drift is scored. The abstract says that outcomes are mixed and leads with a five-seed "conditional go" on gates that were not registered. The budget for H3 was registered at 17,760 evaluations and run at 1,200 and 3,600. The transfer models were swapped for smaller ones. Neither change is mentioned (F-2, P2-E-8).

**P2.4. The title's claim (lines 75, 376).** Fixed-Goal evolution has no novelty score and shows the same signature against its own twins. No arm tests random sparse graphs, although Paper 1 found the signature there. Table 1 prints Fixed-Goal for one row only (F-3, P2-E-2).

**P2.5. The "Deepity Cure" (lines 84, 460 to 524).** The 0.0 niches of the template arm are fixed by the gate, because its texts average an NLL of 6.0 and the cap is 4.2. What changed the count is the generator. The check called ISTA cannot fail when the encoder already fires, and every control scores 100% (P2-E-5). Barin-Pacela et al. report that step as ineffective (L12-9). No blind audit of the rerun exists, and only that would measure coherence.

**P2.6. The library's drift of 0.112 (lines 84, 486 to 524; checked).** The drift of all other library entries is exactly zero in 25 of 25 stored edits. The reported value is the edited text's own change on other concepts. Line 524 says that the cause is undetermined, and `PUBLICATION_ROADMAP.md` has recorded it since 2026-12-15.

**P2.7. Random nulls (lines 430 to 455, 790 to 823; new, checked for Track 2B).** The Track 2B null had 384 evaluations against 2,176 for the evolved arms, under a caption that claims evaluation parity. In Track 2A the null is about 103 texts against 7,200 evaluations (P2-E-3).

**P2.8. "Detail" (lines 287, 425, 630; new, checked).** The score that ranks the archive is never defined. In the code of Track 2A it is the margin, and the two are equal in 246 of 250 stored elites. On the views used for selection the concept part is saturated, so the score ranks texts by how little they excite the negative controls (P2-T-3).

**P2.9. Smaller points.** The "WikiText-2 mean NLL of 3.82" is a mean over eight hand-written sentences, and the stored WikiText value is 3.373 (checked). The table prints winner KoLeo where the plan registers archive KoLeo, on which the raw observer is ahead of the full system (−1.111 against −1.185, checked). The orthogonality win of the Matryoshka dictionary is a property of the dictionary counted five times, and JumpReLU transfers better on both unseen models (P2-E-7). The novel-map fraction divides by identity carriers, which can never be novel (checked). The awakening contrast is set by a threshold that Adam meets by construction, and the code says not to compare it across optimizers (checked). Line 663 names a 6-core workstation; the machine has 12.

## Merged draft, and Papers 3 and 4

**M.1. Topology (merged lines 88, 98, 925, 933; new, checked).** The abstract says that nothing separates block structure from random sparsity except a small lead under Adam. Under momentum SGD on Gemma-2-2B the block mask leads by 6.2 points of retained accuracy and has lower forgetting KL (0.399 against 0.610), both on 5/5 seeds. That lead is larger than either Adam lead. Under Adam on Gemma-3-1B the random mask forgets less on 5/5 seeds. The block mask is written by hand with one block per known task, so it shows what parameter isolation does and says nothing about evolved structure (P4-E-11). Four reviewers reported this.

**M.2. What the sparse graft retains (merged lines 88, 648, 923; Paper 3 lines 84, 99, 545; new, checked).** After six tasks the graft keeps 7% of its first skill on Gemma-3 and 36% on Gemma-2. On two of five seeds per model it ends as the exact identity. The dense port of the same graft keeps 62% and more. A forgetting measure that counts change from an adapter that has switched off is small for that reason. In Suite B1 the graft likewise loses about 95% of its lift on the skills the edit should have spared.

**M.3. "27 to 29 times" (merged lines 88, 923; checked).** The values are m = 64 on Gemma-3 and m = 256 on Gemma-2. The registered arm, m = 256 on both, gives 6.2 and 28.9. Unconfined edits behind the same router already give 5.6 and 12.1. T0, a base-skill set that is never edited here, supplies 91% and 99.7% of the graft's value. The controls that would isolate the span (routed LoRA, routed LoReFT, a random subspace) are coded and were switched off, and the text does not say so (P4-E-3, F-5).

**M.4. The baselines (merged line 391; new, checked).** The draft says the two series use different splits. The code of Suite C1 returns the Suite B2 tasks unchanged. The baselines are weaker in C1 because they were trained for 24 or 35 steps without tuning, against 50 steps with a tuned rate. Against the B2 version of O-LoRA the lead on Gemma-3 falls from 3.4 points (5/5) to 1.5 (3/5) (P4-E-4, C-3).

**M.5. One task carries the Gemma-3 lead (new, checked).** The m = 64 graft beats O-LoRA by 26.4 points on T1 and is behind on the mean of T2 to T6 on 5/5 seeds. All five seeds share one set of prompts and one task order, so the printed p values measure training noise (P4-E-2).

**M.6. The twelve-task suite (merged line 832; new, checked).** On Gemma-3 the arm said to lead has a held-out lift of −0.84 nats, worse than the unedited model, against +1.00 for O-LoRA. It also forgets more (1.113 against 0.950). Neither fact is in the text or the table.

**M.7. Comparators (Paper 3 lines 84, 177, 318; new, checked).** The "soft prompt" is a two-layer MLP on the residual stream, as its 38,560 parameters confirm, so the 198 to 241 times lower KL is not a statement about soft prompts. Static steering picks its vector by the true skill of each test prompt. The code calls this an oracle, and the manuscripts do not mention it.

**M.8. The eight-atom ceiling (merged lines 660, 990; new, checked).** The control that raises the radius left the gain at its calibrated value, so the edit did not grow; accuracy equals the base model's in nine of ten runs. The claim that the plasticity theorem explains the ceiling has no test. A one-seed diagnostic with the gain scaled does rise above the base (P34-T-2).

**M.9. Rounding (checked in the notes of 2026-12-20).** Every Suite A collateral KL below about 1e-3 is dominated by bf16 rounding. The range "0.8 to 6 times" for matched-lift steering compares rounding on Gemma-2. The refutation of P3-H2 stands on the float32 pilot, and Suite A needs a float32 rerun before its KL columns are printed.

**M.10. Verdicts (checked).** Eight hypotheses fail and two are partial; the abstract and line 896 say seven and three. The refutation of P3-H3 on Gemma-3 depends on scoring 0/0 as 1 on three seeds, so there was no gap to cut. The count "2/5" for momentum SGD on Gemma-3 is 3/5, in both manuscripts and ten places. Only P4-H1 has a 70% target, so the statement that three failures are failures of the targets is wrong.

**M.11. Token decay (merged lines 88, 98, 770, 927).** Decay removes repetition because the edit is gone after about ten tokens. On-topic perplexity rises and the concept lift falls by more than half under one auditor. The registered criterion holds on 4/5 seeds on Gemma-3. Xie (2025) and Scalena et al. (2024), both cited, already report the effect, the first on Gemma-2-2B at the same layer (L34-1). "Holds without qualification" has to go.

**M.12. "Dark matter" (merged lines 336, 770, 927; checked).** The Engels ratio rises more for the confined arm than for the free one on Gemma-3 (7.16 against 4.84), against the stated mechanism. The energy outside 256 atoms is below what a random direction gives. Engels et al. use the term for reconstruction error, which is a different quantity.

**M.13. Smaller points.** The "matched-sparsity" mask has 132 and 195 trainable parameters against 69 and 80, because its constructor counts carrier edges (checked). Repetition and collapse are computed by two rules under one label (C-9). The Suite B2 tasks share sentence frames between train and test, and one task gives about three of its four scored tokens away (P3-E-6). LoRA and O-LoRA start Suite B2 worse than the unedited model, so part of their "forgetting" is repair (P3-E-4). "Paper 3 UFR" remains as an arm name in five places.

## Mathematics

The algebra is mostly right: the Gaussian observer results, the anisotropy constants, the tail-KL bound with its factor of 1/4, the Fisher bound of 1/2, Adam's 0.744 step and the minimum-norm ratio were all rederived. The false statements are these.

| Result | What is wrong | Repair |
|---|---|---|
| Paper 2, Theorem 2 part B | The proof assumes copies of one winner only. With more winners at the new position the score falls. "No-go", "revisit cycles" and the cost claim are not derived; the refit it rules out takes 0.12 s. | State it for one repeated winner |
| Paper 2, Proposition 1, last clause | The tanh calibration addresses two of the five failure modes | Limit it to those two |
| Paper 2, Proposition 3 (iii) | The archive can hold two near-clones, by an explicit insertion order | Remove all near duplicates of an admitted candidate |
| Papers 3 and 4, dark matter part 2 | An edit that cancels an active atom leaves zero residual where the bound claims ‖Δh‖. The proof bounds h by atoms active at h′. (Checked.) | Require that the edit not cancel more than ε₀‖h‖, or cut it |
| Dark matter part 3 | The KL bound ignores attention to earlier edited tokens, and the recursion is assumed | Sum over earlier steps |
| UFR+X part 1 | The edited channel may fire on the other skill's prompts | Add dormancy of the edited channel on those prompts |
| Routing theorem | False for the router it defines, which also has an anchor and a competitor | State it for the marginal event |

Span part 3 reads as an average over directions but holds only for the worst case. The numerical ledgers cite scripts that exist in neither repository. Most theorem parts are compared with no measurement; P34-T-12 says which to keep, demote or cut.

## Registration, statistics and disclosure

The plans for Papers 2 to 4 were committed before the first results of each campaign, which the framing reviewer confirmed from the vault's history. The language built on them is too strong. Paper 4 calls its scorecard "verbatim" and "without post-hoc revision", while its summary file lists nine departures, four of them marked post hoc, and the preflight gate was changed after it returned NO-GO. The reported runs repeat an earlier campaign on the same seeds (F-4, P4-E-9). The registered P3-H4 statistic, forgetting at matched target loss, was never computed.

Only Paper 1 says that the first campaign ran on faulty memory. Papers 3 and 4 and the merged draft blame a bf16 library fault that the repository's own note rules out (C-6).

Paper 1 treats five seeds as unable to reach p < 0.05 and withdraws bootstrap intervals. Papers 2 to 4 use one-sided p values and bootstrap intervals throughout. One policy should hold for all.

## Literature

No reference looks fabricated, and the errors listed on 2026-12-09 and 2026-12-10 are fixed. Paper 2's premise, that language models hold fractured representations that forget catastrophically, is stated as fact, and no cited paper tested it (L12-1). Its "untested quadrant" has been entered by Do et al., by Sheppard et al. and by work on symbolic distillation (L12-2). It omits ContextBench, ADAPT and Thompson et al., who already evolve fluent text against SAE latents (L12-7). Three of its four citations for a trade-off between modularity and accuracy report the reverse (L12-10).

The merged draft says that no editor confines writes to a pretrained SAE subspace; MicroEdit, cited in the same paragraph, does (L34-2). Farrell et al., cited as a way to address drift, is the nearest precedent for its negative result (L34-3). Biderman et al. call "learns less, forgets less" the trivial case (L34-4). The WISE, GRACE and LoReFT arms are not the published methods (L34-5). PackNet, HAT and related work on parameter isolation are missing (L34-6).

## What to do first

Text alone fixes most of this. In Paper 2: withdraw the forgetting ratios, replace Track 3 by the rerun, and open with the registered verdicts. In the merged draft: correct the three abstract sentences (topology, forgetting ratios, token decay), the verdict count, the win count and the comparator names, then retire Papers 3 and 4. In Paper 1: bring in the controls of 2026-12-20 and 2026-12-21, using the replacement sentences in P1-E-1 and P1-E-2.

Four smaller runs would settle open points: Paper 1's two ablation arms with copies barred; the held-out critic on the three released Picbreeder genomes; the radius-only control with its gain scaled; and one label-free static steering arm. Three larger ones decide what can be claimed at all: a random sparse arm in Paper 2's Track 1, routed LoRA with a random subspace in Suite C1, and Suite A in float32.

The material supports three papers. The first is Paper 1's selector as a near match to novelty search, with the interaction between elitism and mean-of-k novelty as its finding. The second is a study of what the novel-map and symmetry proxies measure, built on the random-graph and Picbreeder controls. The third is the merged negative result. Paper 2 has no publishable positive claim until its Track 1 has a sparsity control and a matched-adaptation table.

## Limits

I did not check the findings that are not marked "checked", and nobody checked these: whether equally tuned or routed baselines close the gaps in Suite C1, since those arms were never run; whether the held-out critic's zero is meaningful; whether Paper 1's no-score arm still narrows with copies barred; and the coherence of any text in Paper 2. The mathematics of Paper 1 was rederived on 2026-12-20 and not again. One reviewer's count was corrected: "detail" equals the margin in 246 of 250 stored elites, not in all 250.

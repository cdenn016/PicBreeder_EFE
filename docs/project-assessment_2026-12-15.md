# Project assessment: findings, novelty and publishability of Papers 1 to 4

Written 2026-12-15, after the registered reruns, the audit remediation and the manuscript updates of Papers 1, 2 and 3. Paper 4's manuscript still quotes the earlier campaign; its assessment below uses the rerun's computed hypothesis verdicts. Novelty judgments rest on the prior art already cited in the manuscripts and found during their reviews, not on a fresh literature search, which a submission would need.

## Verdict

One paper is publishable after modest further work: Paper 1, at an evolutionary-computation or artificial-life venue, or an open-endedness workshop. Papers 2, 3 and 4 do not support their registered claims on the rerun. Most of their hypotheses are refuted, and their positive remainders are narrow. The project's unifying thesis has not held up: that open-ended, novelty-driven search yields unified factored representations (UFRs) that edit and forget better.
- In Paper 1 the representational effect appears, but it is not specific to the novelty selector and brings no forgetting advantage.
- In Papers 3 and 4 the UFR-based adapters lose to ordinary baselines on every registered efficacy test.

The honest publication strategy is one solid Paper 1, plus one consolidated negative-results paper drawn from Papers 3 and 4. Paper 2 should be cut down to what survives, or held back until its blind audits are repeated.

## Paper 1: Expected Free Energy Picbreeder (ten seeds)

**What holds.**
- **Memory and spacing:**
  - The closed-form RFF-BLR posterior contracts monotonically, and the selector revisits old regions less than any compared selector (4 late revisits in 22,800).
  - Its archive spacing (KoLeo, float64) is 12.0 times that of pixel surprisal and 10.5 times that of ASAL k-NN novelty, on 10/10 seeds.
- **Collapse prevention:** with an objectness utility, the epistemic score is what prevents collapse; without it the spacing shrinks 11-fold and late revisits reach 12.7%, on 10/10 seeds.
- **Evolved networks versus gradient-trained twins:** layerized evolved networks use about a tenth as many novel feature maps as gradient-trained twins of identical architecture that draw the same picture. Per live unit they use fewer than twins four times as wide (0.70 against 0.93, 7/8, p = 0.016). The live-unit denominator was chosen after seeing the data, and the paper says so.

**What does not hold or is qualified.**
- **Spacing against stronger models:** a replay-trained RND ensemble spaces its archive slightly more evenly (p = 0.023), and an exact GP more so.
- **Diversity outside the selector's space:** on CLIP, which no selector sees, the selector's populations rank third.
- **Cascading:** it improves the best genomes (+13.7% top-8, p = 0.016), but not after Holm correction.
- **Isolated bursts:** a budget-matched direct search beats them.
- **Forgetting and selector specificity:** the evolved networks forget as much as their twins. The UFR signature appears equally under a neural RND selector, so it is not specific to the closed-form score.
- **Twin parity:** only 4 of 10 genomes have twins that draw the picture at parity, which restricts the comparison to images gradient descent finds easy. The pre-registered factorial that would separate NEAT growth from open-ended selection could not be run.

**Novelty.** Each component has precedent:
- novelty search (Lehman and Stanley);
- ASAL's foundation-model novelty;
- elliptical-bonus exploration (E3B, Henaff et al. 2022), whose bonus is the same quadratic form as this BALD score;
- posterior-variance and RND novelty;
- the FER/UFR analysis of Kumar et al. (2025).

The contribution is the combination and the evidence: a memory-preserving closed-form selector for Picbreeder-style evolution, a careful ten-seed comparison against six selectors, and an automated-selector replication of Kumar et al.'s UFR observation with matched gradient twins. The replication is the most interesting scientific result. Its caveats are that the effect is not specific to the selector and is confounded with NEAT's incremental growth. The recent "Are UFOs real?" paper (Sheppard et al. 2026) bears directly on UFR claims and must be engaged in detail before submission.

**Publishability.** A credible full paper for GECCO, ALIFE or Artificial Life, or a NeurIPS/ICLR open-endedness workshop. A main-track ML venue is unlikely: the gains are modest and partly ties, the experiments use one substrate, and recognizability rests on the authors' judgment. Before submission:
- retrain the selector-table twins (the open 20-hour TODO);
- add a held-out critic or a small human rating for the cascading claims;
- state the post hoc choices up front (the manuscript already lists four).

## Paper 2: LLM latent Picbreeder (registered five-seed rerun)

**What holds.**
- **Matryoshka versus JumpReLU:** Matryoshka dictionaries support more valid niches (1.53 times) and less redundancy than JumpReLU, the cleanest positive.
- **Track 1:** at five seeds both LLM teachers pass the six legacy gates. The unreported ten-seed run is NO-GO or PARTIAL under the registered gates, so the Track 1 result is fragile and rule-dependent.
- **Track 2B:** the executable DSL companion reaches a conditional go (5/6 gates).
- **Cross-family transfer:** evolved concepts transfer to Pythia-160M and GPT-2 (AUROC 0.898 and 0.892). But the Mad-Libs control also transfers (0.82 and 0.74), and an in-sample-null bias of about +0.02 applies to both. The effect is the margin over the control, not the AUROC.

**What fails.**
- **H1, observer ablation:** passes 1 of 5 gates.
- **H2:** NO-GO. Multi-view EoT now raises the false-positive rate (4.24% against 3.34%) instead of cutting it.
- **Track 3:** the shared-weight router passes 9/12 gates, NO-GO/PARTIAL. Its forgetting advantages lose significance.
- **Horizon scaling:** mixed.
- **Modular proposition library:** loses to LoRA, GCG and direct evolution on unrelated drift. The cause is undetermined.
- **Deepity cure:** the blind audits that supported this headline were not repeated in the rerun, so it currently has no supporting evidence.

**Novelty.** Open-ended concept evolution in an LLM's SAE latent space, with a calibrated Bayesian observer, is an uncommon framing. The paper's breadth (three tracks, a DSL companion, scaling, theory) makes the contribution hard to state, and most registered hypotheses now fail.

**Publishability.** Not as a single main-track paper in its current form. Viable options:
- a focused paper on dictionary choice (Matryoshka against JumpReLU) for search-based steering;
- an honest workshop paper on what failed and why;
- holding the Deepity claims until the blind audits are rerun.

## Paper 3: UFR adapter grafting (registered five-seed rerun)

**What the rerun shows.** All five registered hypotheses (P3-H1 to H5) are refuted on both Gemma-3-1B and Gemma-2-2B.
- **Lift:** soft prompts and dense MLPs beat the UFR graft on lift (UFR about 0.6 times the dense MLP), and soft prompts win fluency-gated lift on 5/5 seeds.
- **Low collateral KL:** the graft's low off-topic KL comes with very small lift. That is the expected signature of an adapter that does little, not of a selective one.
- **Static steering:** at matched lift it costs only 0.8 to 6 times more KL.
- **Revisits:** lag-10 revisit is about 0.8.
- **Random sparse mask:** it forgets as little as the sparse DAG or less (its distillation data was truncated; P3-15).

**Novelty and publishability.** The theory sections are internally coherent: the SAE-span graft law, the KL stability bounds and the dormancy argument. The experiments refute the practical claim they were meant to support. A main-track empirical paper is not supportable. A negative-results paper (for example at an "I Can't Believe It's Not Better" or failure-modes workshop) is defensible if it is framed around the lift-versus-collateral trade-off and the confounds found.

## Paper 4: plasticity frontier (rerun verdicts; manuscript not yet updated)

**Rerun verdicts on both models:**

| Hypothesis | Gemma-3-1B | Gemma-2-2B |
|---|---|---|
| P4-H1 (dynamic SAE recruitment advances the frontier) | NO-GO | NO-GO |
| P4-H2 (dark matter) | PARTIAL | PARTIAL |
| P4-H3 (twelve-task stress suite) | NO-GO | NO-GO |
| P4-H4 (shared-bank UFR) | PARTIAL | PARTIAL |
| P4-H5 (cross-SAE replication) | not computed | NO-GO |

**H2 detail:**
- Holds: SAE fluency beats persistent KV writes, and target-window token decay cures repetition loops.
- Fails: dark-matter efficiency.

**H4 detail:**
- Fails on both models: the abstract's "UFR beats matched random sparsity 5/5 on both models".
- Holds only on Gemma-3: the momentum-SGD forgetting flip.

**Publishability.** The surviving findings are practical and narrow. Free-residual writes put most edit energy into SAE dark matter and cause repetition loops, and a target-window token decay cures them. That fits a short paper or workshop paper, or a section of the consolidated negative-results paper. The manuscript must first be updated to the rerun, as Papers 2 and 3 were.

## Recommended plan

1. **Paper 1:** prepare for submission. Retrain the selector twins (20 h), add a held-out critic or a small human rating, engage Sheppard et al. (2026) in Related Work, and pick the venue (GECCO or ALIFE full paper, or an open-endedness workshop).
2. **Paper 4:** update the manuscript to the rerun, so all four manuscripts agree with the registered results.
3. **Papers 3 and 4:** consolidate into one negative-results paper on SAE-span adapter grafting. Its thesis would be that confining edits to an SAE span buys collateral safety mainly by limiting plasticity. The token-decay cure for dark-matter repetition would be its positive finding.
4. **Paper 2:** decide between rerunning the blind Deepity audits (needed for its headline claim) and narrowing the paper to Matryoshka against JumpReLU plus cross-family transfer measured as a margin over the Mad-Libs control.
5. **Program level:** the claim that novelty-driven open-ended search produces UFRs that help editing is not supported anywhere in the rerun evidence. Any future framing should present UFR emergence as a descriptive finding (Paper 1), not as a mechanism for better adapters.

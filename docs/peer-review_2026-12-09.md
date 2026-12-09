# Peer review of the four EFE-Picbreeder manuscripts, 2026-12-09

Six reviewers read the manuscripts under `Research/manuscripts/` (`efe_picbreeder`, `llm_efe_picbreeder`, `ufr_adapter_grafting`, `p4_plasticity_frontier`): one referee per manuscript, one checker for the mathematics across all four, and one reviewer for novelty, citations and falsifiability. Each referee also read the code audit of the same date (`docs/audit-results_2026-12-09.md`) and mapped its findings to manuscript claims. The reviews are condensed from the reviewers' reports and have not been adjudicated. No manuscript was edited, and no experiment was run. This file is kept in the code repository and not in the vault because it quotes experimental numbers and repository paths.

The repository and the Paper 1 manuscript changed between the audit and this review: a second remediation commit (`dcc2d0f`) and a further set of re-runs (`outputs/r2_verify_p1/`) exist, and the manuscript was saved at 14:35 on the review date. Reviewer statements about what is "fixed" refer to that state.

## 1. Referee report: `efe_picbreeder` (Paper 1)

**Claims.** A z-scored BALD score from an online RFF Bayesian-linear-regression observer over frozen DINOv2/CLIP embeddings, divided by a two-view jitter variance, replaces the human selector in CPPN-NEAT Picbreeder and beats pixel-surprisal, ASAL k-NN and RND baselines on archive spacing and revisits. The evolved CPPNs are said to carry unified factored representations relative to SGD twins, and an EoT objectness prior, a 64-niche archive and refinement bursts are said to yield recognizable objects and better detail at matched budget.

**Recommendation: major revision.** Most tables rest on runs that predate the code fixes the method section describes, Table 1 mixes three code states, and the UFR headline in the title and Discussion is not supported by the paper's own Table 2.

### Major concerns

**M1. Provenance.** Timeline: first remediation `03d568b` (12-08 15:21), Wave C re-runs (12-08 23:53 to 12-09 01:23), second remediation `dcc2d0f` (12-09 11:49), R2 re-runs (12-09 12:01 to 14:31).

| Manuscript item | Source artifact | Code state |
|---|---|---|
| Table 1 rows A and Full Neural (l.263, 266) | `outputs/wave_c_p1_reverify/ablations` | post-`03d568b` |
| Table 1 row RFF-BLR (l.267) | `outputs/r2_verify_p1/ablations` | `dcc2d0f` |
| Table 1 rows B (ASAL) and C (RND no replay) (l.264-265) | `outputs/ablations_5seed` (12-04) | pre-remediation |
| Table 2 and P3 row of Table A4 | `outputs/r2_verify_p1` | `dcc2d0f` |
| Table 5 orthogonal ablation (l.401-435) | `outputs/phase10_ablation_5seed` (12-04), SDs rescaled to ddof=1 | pre-remediation |
| Table 7 cascading (l.501-535) | `outputs/wave_c_p1_reverify/cascading` | post-`03d568b`, before the D1 fix |
| Table 3, Table 6, Tables A3-A8 except P3 | outputs dated 12-02 to 12-04 | pre-remediation |
| Every figure in `figures/` | dated 12-02 to 12-04 | pre-remediation |

The referee recomputed the Table 1 rows from the three `summary.csv` files and they match this mapping. Baselines B and C are therefore not code-matched to the other three rows although l.280 calls the comparison "matched-code"; between the 12-04 run and the fresh run RFF-BLR itself moved from 18.18 to 23.33 hidden nodes and from 0.0037 to 0.00515 jitter, a shift as large as the claimed ASAL jitter contrast ("−37.6%", l.280 and abstract). Row C is the uncalibrated RND (41.4% pinned dead units pre-fix; calibration alone moved RND+Replay KoLeo from −1.777 to −0.571), so it no longer isolates replay. The claims that fall with this are "2.13x wider spacing" over RND without replay, "103.5x" fewer revisits, and the "25.0x–103.5x" range. Line 222 describes the D1 fix (normalized weights for injected archive parents), yet no branching, scaling, exaptation or cascading run postdates it. Fig. 2 plots the pre-fix regimes while Table 1 reports different runs; Fig. A1 (l.872) gives Seed 42 as 12 hidden layers and 149 slots where l.295 and Table 2 give D=9 and 18/81 slots; the cascading figures (l.540, l.889) come from the 12-04 run. "140/140 unit tests passing" (l.248) is stale. Required: re-run every arm of every table on one commit, state the commit, regenerate all figures, and remove "matched-code" until it is true.

**M2. The UFR claim is not supported by Table 2.** After the B1 fix the abstract-lineage evidence (l.297-331, n=3) is: novel maps 11.00 against 15.67 for the SGD twin (1.42x, no p-value; minimum attainable 0.25); raw active symmetry worse for EFE (1.162 against 1.111); PCA symmetry 2/3 seeds, p=0.75; SGD better on sweep straightness, minimum identity retention, sweep symmetry energy and symmetry preservation; dense forgetting worse for EFE (1.21x, p=0.75); sparse forgetting 0.78x at p=0.75 with EFE worse on DINOv2 drift. The only consistent result is column-sweep jitter, 3/3, p=0.25. The title, l.333 ("rules out under-fitting as the cause of SGD fracturing"), l.388 and l.550 overstate this. "6.9x fewer than ReLU" compares 11 of 15.67 structural units with 76 of 97.67 ReLU units; the fractions are 73.1% and 75.8%. The structural restriction is arbitrary for the SGD twin, whose pass-through slots are trained dense. Twins are under-fit (Seed-137 dense twin 33.95 dB against a 38 dB target; sparse twins at 26.65 to 31.09 dB). Twin-retraining variance exceeds the effect: for Seed 42 at the same checkpoint and learning rate the sparse SGD held-out MSE was 0.02728 in one run and 0.00641 in the next, with the EFE value unchanged. The interpretation cannot fail, since dense EFE forgetting more is read as "UFR+X" and sparse EFE forgetting less as "UFR". "216x" is one object; on *mushroom* the sparse DAG has 4x higher drift. "42.50 dB object twin PSNR" in the abstract is the cap and not the mean (38.75 dB). Required: several independently trained twins per genome, at least five genomes, a sparse SGD control for objects, and a title, abstract and Discussion matching the result.

**M3. The pass-through correction (audit B1) is applied in one table only.** Still on all-slot denominators from pre-fix runs: Table 3 (l.354-357, "13.0% vs. 93.1%", "7.7x") and Fig. 4 caption; Table 5 UFR rows (l.428-430), including the abstract's "−11.6% PCA symmetry, 5/5"; Table 7 slot efficiency (l.520); Table A5 (l.763), Table A6 (l.790-798), and l.449.

**M4. "Exact" observer language and Proposition 1.** Line 282 now reports that at N=2,400 the RFF novel variance is 0.107 of the exact-kernel GP's and the novel-to-seen contrast is 3.09x against 11.54x, confirming audit H1 on real embeddings. Uncorrected: "exact Bayesian observer" (l.95), "exact memory against limit cycles" (l.86), Fig. 1 (l.133), "exact Woodbury memory" (l.280), l.550. Proposition 1 ends "precluding limit cycles" (l.181), which monotone variance at a fixed point does not imply for the population dynamics. The Proposition 2 proof's "finite-p RFF adds $O(p^{-1/2})$" (l.600) is not uniform in N, given a measured factor of 9.4. The closing sentence of l.282, that within-generation z-scoring preserves novelty ranking, is unmeasured (no rank statistic in `run_r2_verify_p1.py`). The 2,000-generation run assimilates 24,000 winners into p=1,024 and its revisit rate rises ninefold with length (l.473). Required: per-generation rank correlation between RFF and exact-GP BALD on real runs, the share of late-run score variance from the jitter term, and one arm with an exact kernel posterior or $p \gg N$.

**M5. Statistics.** n=5 with an exact-test floor of p=0.0625, about 60 uncorrected paired comparisons in Table 5, and "CI excludes 0" offered where the sign-flip p is at least 0.125 (l.394, 444, 523, 544, abstract "+7.41%, 4/5"). The same five seeds were used through development (the Phase 12C archive-ranking change at l.499 followed an observed loss) and for the reported tests. Required: at least 10 fresh seeds for headline comparisons and no bootstrap CI as an inferential device at this n.

**M6. The cascading headline is the treatment's own objective.** Top-8 `u_detail,EoT` (+12.77%, 5/5) is the burst inner-loop objective scored by the same critic on the same two deterministic views. On the metric neither arm optimizes, Flat leads (max broad margin 0.0512 against 0.0461, l.515), and Flat wins niches 5/5 and both effective ranks 5/5 at the same p. "28/29 paired burst-targeted concepts" compares concepts chosen because the treatment was applied to them. "29.6 cross-concept cascades" (72.9% of final elites descend from burst elites) is equally a lineage-takeover measure under D1. Required: a held-out detail measure, a Flat arm with matched injection and no refinement, and a rerun on fixed code.

**M7. "7.06x fewer false positives" does not survive** (audit C6): the 2-view survival metric is the EoT arms' own admission criterion on identical views, at p=0.125, which the manuscript omits. On the held-out stresses in the same table Full is 98.44% against 98.11% (2/5) and loses on multi-scale.

**M8. Baseline fairness.** ASAL k-NN is run without the jitter penalty (l.250) and then judged on jitter. RFF-BLR is not the lowest-jitter regime (Baseline C 0.00224 against 0.00515). Against the one calibrated strong baseline it ties on KoLeo (p=0.75); ASAL leads on both DINOv2 effective ranks and pixel surprisal on CLIP effective rank. The wall-time claim compares runs from different sessions. Control A shows that some diversity pressure is needed, not that BALD is.

**M9. Revisit rates across embedding spaces** (audit C7; l.394, Table A5 l.759): undisclosed. **M10. Isolated exaptation controls** (audit C9; l.497, Table A7): the Gen-0 controls gained more (mean +0.0338) than the in-basin bursts (+0.0125), and "all 5/5 in-basin stepping stones reach positive" is trivial because all five started positive. **M11. Single-seed sections with causal language**: scaling (l.449, Table 6; encoder and $\lambda_{\text{prag}}$ both change between columns; the niche count is non-decreasing by construction; frontier pool inert per D2; 53 of 157 elites duplicated per D8), lens ablation (l.284), weight space (l.290, Table A3; the only matched pair goes the other way).

### Minor concerns

No code URL or commit; concept prompts, controls, detail templates, NEAT thresholds and the RFF seed unlisted. Thread counts differ between cohorts. l.228 gives BALD about 0.19 at generation 199 where Fig. A8 gives 0.282. Table A4 mixes horizons and population SD (audit B6). "Minimizing EFE" (l.86): the implemented score is a z-scored BALD plus a z-scored utility under Boltzmann sampling, and the ambiguity and risk terms of Eq. 5 are not computed. The BALD score of Eq. 4 depends only on inputs, so it is a kernel novelty measure (log of one plus a ridge leverage score over noise) and its relation to GP-variance novelty search should be stated.

Arithmetic that checked out: evaluation totals, exp(ΔKoLeo) ratios, revisit counts, Table 3 ratios, Table A6/A7 means, Table 2 counts, RFF-versus-GP figures.

### Audit findings mapped to the manuscript

| Audit | Manuscript location | Status in this draft | Claim survives? |
|---|---|---|---|
| C1 | Tables 1, 5, 7; all figures | Table 1 rows A/Neural/RFF and Table 7 updated; the rest pre-fix | Partly |
| C2 | Table 1; l.280 | Fixed for A, Neural, RFF; not for B and C | RFF vs. A and RND+Replay yes; vs. ASAL and RND-no-replay no |
| C3 | l.290, 327, 333, 727; abstract "0.78x" | Fixed; reported as non-significant | As a null result only |
| H1 | l.282, 556 added; l.86, 95, 133, 181, 280, 550 unchanged | Measurement added and confirms H1 | No for "exact memory" and "prevents limit cycles" |
| B1 | Table 2 fixed; Tables 3, 5, 7, A5, A6, Fig. 4, Fig. A1, l.449 not | Partial | "7.7x" no |
| B6 | Table A4 | Not addressed | SDs understated if ddof=0 |
| C6 | Abstract "7.06x"; l.413, 444 | Not addressed | No |
| C7 | l.394; Table A5; Fig. A2 | Not addressed | Direction yes, magnitude no |
| C8 | l.394, 444, 523, 544; abstract | Not addressed | No as evidence |
| C9 | l.497; Table A7; Fig. A5 | "Matched" dropped, inference kept | No |
| C11 | l.290; Table A3 | Not addressed | No |
| C12 | Table 5 l.412-413 | Not addressed | Unverified |
| D1 | l.222 describes the fix; Tables 5, 6, 7, A6-A8 predate it | Text/data mismatch | Branching results need a rerun |
| D2, D8 | l.222; Table 6 | Not disclosed | Frontier pool inert; elite counts inflated |

Not checked by this referee: nothing was executed beyond one CSV aggregation; per-seed values behind Tables 3, 5, 6, 7, A3-A8; figures (captions and file dates only); bibliography; proofs line by line.

## 2. Referee report: `ufr_adapter_grafting` (Paper 3)

**Claims.** A 37 to 51 parameter evolved sparse DAG, added to the residual stream of frozen Gemma-3-1B and Gemma-2-2B inside an 8-atom SAE decoder span, gives conditionally dormant steering with zero out-of-span leakage and far lower collateral KL than LoReFT and soft prompts. The paper also claims 5x to 25x less continual forgetting than dense in-span adapters and 499x to 8,221x less than LoReFT/LoRA/O-LoRA, at the cost of a "plasticity ceiling" near 25% top-1, with four theorems and five pre-registered hypotheses.

**Recommendation: reject in current form; resubmission needs a full re-run.** The proposed adapter does not measurably change the model on the continual tasks (top-1 equals the frozen base, lift is +0.002 nats on Gemma-3), so every headline ratio compares a near-null intervention with arms that moved, and the Suite B tables mix pre-fix leaky-split rows with post-fix rows.

### Major concerns

**M1. The method is not shown to learn the continual tasks.** Tables 3-4 (l.445-446, 477-478), abstract l.84, l.538, scorecard l.568. Gemma-3 current-task lift is +0.002 ± 0.004 (SGD) and +0.002 ± 0.003 (Adam) nats; top-1 is 0.253 to 0.254 against 0.255 for the Static CAA floor; Gemma-2 top-1 is 0.255 against a stated base of 0.2539 (l.469). In the clean matched-split re-run (`outputs/r2_verify_p3_p4/runs/block_b_gemma3_1b_seed_{42,137,256,512}.json`; four of five seeds, 35 steps per task, FP32 `lm_head`) base top-1 is 0.2227 and both UFR arms score 0.2227, with `top1_above_base_floor_t1_t6 = 0` on every seed; the seed-42 per-task accuracy row for UFR is identical to the base row. A frozen model with no adapter has forgetting KL 0, WikiText KL 0, no intruders and the same top-1. The l.538 statement that UFR reaches "66.9% / 64.2%" of baseline accuracy is the base rate divided by the baseline. The abstract's "plasticity ceiling: plateau at 25.3%–26.1%" never says this is base accuracy. Required: a no-adapter row in every table, top-1 and lift reported above base, and at least one continual task where the UFR arm beats base by more than seed SD before any forgetting claim.

**M2. Forgetting and collateral ratios are not at matched effect size** (audit G3; l.84, 99, 533, 536, 568, 743-758). Forget KL per nat of current-task lift from the manuscript's own tables:

| Arm | Gemma-3 | Gemma-2 |
| :--- | :---: | :---: |
| Sparse-DAG UFR (Adam) | 0.37 | 0.10 |
| Dense UFR+X (Adam) | 0.078 | 0.103 |
| Dense MLP 1.2k | 0.087 | 0.090 |
| Dense MLP 9.2k | 0.083 | 0.097 |
| CAST | 0.016 | 0.025 |
| LoRA-qv | 0.60 | 0.47 |

On Gemma-2 the "5.26x less forgetting than dense UFR+X" (l.533) equals the 5.1x smaller lift. On Gemma-3 the sparse DAG forgets about 4x more per nat than the dense MLP and about 23x more than CAST. The same confound runs through Suite A: the paper's Theorem 2 says KL is quadratic in the perturbation, yet "20–41x lower KL than LoReFT" compares lifts of 0.0375 against 0.325 and 0.0174 against 1.17; the paper's radial sweep (l.685) shows UFR at 5x $\rho$ reaching lift 0.145 at KL 0.0192 while LoReFT r=1 has lift 0.245 at KL 0.0221 (l.337). "210x–808x lower KL than soft prompts" compares a lift of 0.0375 with 1.158. Required: forgetting and collateral reported at matched lift as Pareto curves, and the unmatched ratios removed.

**M3. Suite B tables are hybrids of pre-fix and post-fix rows** (audit G1, G5; Tables 3-5 l.437-492; l.536, 538, 576; l.743-759). The referee confirmed that the non-† rows equal `outputs/p3_suite_b_gemma3_1b/summary.json`, the pre-remediation artifact, and the † rows equal the Wave C report. "8,221x" is 6.14488 (post-fix LoReFT, new splits) divided by 0.000747 (pre-fix UFR, old splits). The sign-flip p-values and bootstrap CIs at l.743-759 pair seeds across different test sets and code versions. Line 538 admits the non-† rows are "verbatim-split memorization", yet LoRA-qv at 0.841/0.882 stays in the tables and in the abstract's "38.0%–88.2%". "All 14 arms start from matched T0 parity" (l.432) is false in the JSON: `t0_lift` is 0.037 for UFR, 0.324 for LoReFT r=4 and 0.810 for LoRA/O-LoRA.

**M4. Unrestricted baselines are mis-tuned** (audit G4; l.455, 457, 487, 489). The † rows show current-task lift of −2.348 (LoReFT r=4) and −0.895 (O-LoRA) on Gemma-3 and −0.931 and −0.989 on Gemma-2, printed without comment; their forget KLs are the numerators of the headline ratios. With validation early stopping in the block B run, LoReFT r=4 goes from lift −0.68 and forget KL 4.38 to +1.44 and 1.14; O-LoRA from +0.34 and 0.96 to +1.14 and 0.46. Suite A baseline steps and learning rates are not stated in the text.

**M5. "Exact zero orthogonal leakage" does not describe the forward pass that was run** (audit G8; l.84, 99, 367, 544, 674; "Orth Leak 0.000" columns). The 4.2e-7 figure is an FP32 recomputation. Block B measures the realized out-of-span fraction of `(h+dh)_bf16 − h_bf16` at 0.289 (Adam) and 0.300 (SGD) for the UFR arms on Gemma-3, the same order as the 0.4269 used to disqualify the spherical lock; the dense MLP is at 0.075. LoRA/O-LoRA "1.000" leak and LoReFT intruder "0.00" are constants cited as measurements (l.536, 568). Theorem 1(1) is true in exact arithmetic; the empirical claim does not survive.

**M6. "Exact off-topic dormancy" is never observed.** Line 372 states "zero prompts hit exact 0.0 KL". In Suite A the graft changes 42.5% of off-topic greedy continuations on Gemma-3 (l.367); at T6 on Gemma-2 the UFR arms keep 20.0% to 22.5% off-topic exact match against 100% for base and 50% for CAST (l.519-523). The abstract and scorecard cite only the Gemma-3 figure.

**M7. P3-H1 "GO" on Gemma-2 comes from a diverged control and a different rule** (audit G6; l.367, 369, 556, 707, 718). The soft-prompt control has test lift −1.61 and PPL ratio 1.71. The repository's current scorer (`run_p3_suite_a_gemma2.py:2791-2815`, changed in `dcc2d0f`) says a non-positive-lift control can never grant GO and caps the verdict at PARTIAL, so the manuscript's GO fails the code's present rule. Control recipes differ between models and are not stated.

**M8. Statistics** (audit G13, G10, G7). All four scripts call `build_suite_a_dataset(seed=42)`; seeds vary only evolution and optimizer randomness. The floor p_one = 0.0312 is cited as support in 31 of 42 rows of the extended tables with no correction; no comparison reaches two-sided 0.05. H5 picks Adam or SGD per metric after the fact (l.536). With FP32 `lm_head`, UFR T6 wiki KL is 5.3e-5 / 3.5e-5 against 2.3e-4 / 1.1e-4 in Table 3 (different split and step count, so indicative). The guard claim "0/4,340 triggers on Gemma-3-1B" (l.309) refers to an outcome-conditional guard; forced two-pass consensus on Paper 4's Gemma-3 seed 42 found 57 of 343 eval calls mismatched at ≥ 1e-3. Gemma-2 base Integrity-32 is 0.688, 0.700 and 0.71875 in three places.

**M9. "Cross-architecture replication" is two different experiments** (audit G12): B1 steps 60 against 40, B2 steps per task 50 against 24, dormancy margin, evolution schedule, batch size, STE variant, soft-prompt recipe and H1 rule all differ, and several results reverse between models (dense MLPs beat UFR on A-Test lift 3x at equal KL on Gemma-2, l.343, 348, while l.375 reports only the Gemma-3 direction).

**M10. "Pre-registered … without revising kill criteria"** (l.84, 97, 544, 549) cites no registration document, date or hash; code, results and docs enter the repository in one commit. The scorecard's "sweeps LoReFT/LoRA/O-LoRA 5/5 on … Integrity-32, intruders" (l.568) is contradicted on Gemma-2 (baselines 0.738 to 0.788 against 0.725 to 0.731 for UFR).

**M11. Theorem 4's "exact live confirmation" restates Adam's update rule** (l.293, 421, 565): any weight with nonzero gradient moves by about $\eta$ on its first Adam step. The random-mask control already shows evolved topology adds nothing (l.426, 533), and that control has 104/88 parameters against 51/37 with distillation $R^2$ of 0.832 while being called "matched-sparsity … T0 parity" (l.381).

**M12. Abstract and conclusion overstate** (l.579, 99). The Limitations paragraph (l.576) does not mention the near-zero lift, mixed-provenance tables, baseline tuning, the precision floor, the shared dataset across seeds, or the protocol differences.

### Minor concerns

|ΔPPL_off| = 0.83% (l.367) against Table 1's 0.27%. Port error given as 1.79e-7, 1.20e-7 and 1.01e-6 in different places. Null-anchor BALD separation reverses rank between pre-flight and Suite A without comment. Line 424 omits that on Gemma-3 compatible edits the dense MLP forgets less than the sparse DAG with 8x the CE drop. "Max Wiki PPL" below 1 for two Gemma-2 baselines is unexplained. The collapse flag is 50% on ungrafted Gemma-2 (l.508) and blind fluency pass is 45% on ungrafted Gemma-3 (l.518). A lift of +0.0375 nats is a 3.8% relative probability change; no practical significance is argued. $L_{\text{tail}}$ is never estimated, so the Theorem 2 bound is never compared with data.

### Audit findings mapped to the manuscript

| Audit | Where the manuscript repeats it | Survives? |
| :--- | :--- | :--- |
| G1 | † rows replaced; non-† rows pre-fix (l.437; abstract "38.0%–88.2%") | No |
| G2 | Not mentioned | Unverified without a no-resume re-run |
| G3 | l.536 "8,221x … 1,163x"; l.533 "17.75x" | No as an efficiency claim |
| G4 | l.455, 457 printed without comment | No |
| G5 | l.743 "8,220.5x 5/5 0.0625 0.0312" | No; pairing invalid |
| G6 | l.369, 367, 556 | No |
| G7 | l.309, 634, presented as a strength | Weakened |
| G8 | l.367, 84, 99, 544; table columns | No |
| G9 | l.367, 536; Max Wiki PPL columns | Unverified |
| G10 | l.445-446 and every ratio built on them | Denominators unreliable |
| G12 | l.770, 305 | "Replication" not justified |
| G13 | l.309 (floor disclosed, shared dataset not) | No inferential claim survives correction |
| G14 | l.309, 631, 538 "strictly disjoint" | Overstated |
| G15 | l.381 | Mislabeled |

Not checked by this referee: proofs beyond constants; literature; figures; the bibliography; audit code assertions G2, G9, G11, G14 (taken from the audit). The block B re-run is incomplete (Gemma-3 only, four seeds) and is indicative, not a replacement table.

## 3. Referee report: `llm_efe_picbreeder` (Paper 2)

**Claims.** A frozen LLM plus SAE can act as a goal-free "teacher" for an EFE/BALD-driven evolutionary loop, and the evolved sparse students are unified factored representations that forget far less under localized edits than dense SGD, LoRA and layerized twins (Tracks 1 and 3). A frozen-whitened RFF-BLR observer, a calibrated SAE bank with discrete EoT, and a three-part "Deepity Cure" are said to make open-ended text evolution produce coherent, concept-grounded, cross-model-transferable propositions (Track 2A), with a scorecard of H1 Partial, H2 GO, H3 substrate-dependent, H4 GO, H5 split.

**Recommendation: reject in current form (resubmit after rerun).** The two GO verdicts (H4, H2) are not supported: the paper's own controls show the "UFR" signature and the forgetting advantage come from sparse NEAT and from Adam's step normalization, and the H2 "cure" rests on one unblinded rater scoring 16 strings from one seed for fluency.

### Major concerns

**M1. The EFE loop and the LLM teacher are not shown to cause the UFR properties** (Table 1 l.338-372; l.374; Table 7 l.547-548; scorecard l.652). From `outputs/wave_c_p2_p3_reverify/parts/lc02_primary_gemma3_1b.json`, the source of the manuscript's Track 1 numbers: Fixed-Goal direct evolution against the SGD twin gives novel-map fraction 0.314 against 0.905 (5/5) and PCA symmetry 0.258 against 0.690 (5/5). Cascading EFE against Fixed-Goal on the same teacher wins novel maps on 2/5 seeds (p_two = 0.75), is worse on PCA symmetry (0.385 against 0.258), and is worse on compatible-edit Adam forgetting (0.00600 against 0.00392, 1/5). Flat EFE has the lowest novel fraction of all arms (0.165). Table 1 reports only the one Fixed-Goal comparison EFE wins. In Track 3, Direct Multi-Task NEAT with no BALD beats EFE on single-step Other-7 interference (0.00066 against 0.00165) and held-out $R^2$ (0.460 against 0.374), and the code's gate `compat_adam_beats_direct_neat` is False. Required: report every EFE-versus-control comparison on every UFR and forgetting metric and restate the claim as "sparse NEAT students" unless EFE separates from those controls.

**M2. The headline forgetting ratios (35.46x / 17.96x / 22.43x; abstract l.84, l.574, l.660) are specific to Adam and not matched on how far the edit moved.** Target adaptation ratio (lower is more adapted, Table 7 l.549): EFE 0.230, UFR+X 0.023, SGD twin 0.016, LoRA 0.003, so the dense baselines completed the edit 10 to 77 times more fully. Under vanilla SGD (l.550) every dense baseline has lower Other-7 interference than EFE (UFR+X 0.00018, LoRA 0.00041, SGD twin 0.00116 against 0.00255) while adapting further. Networks are toy scale (37 edges, $\mathbb{R}^8 \to (0,1)^8$), and "Rank-4 LoRA" in the abstract reads as an LLM LoRA result. Required: forgetting-versus-adaptation curves at matched target loss across optimizers and learning rates, with the SGD result in the abstract.

**M3. H4 "Confirmed (GO)" contradicts the code's own gate outcomes.** The post-fix Track 3 verdict in `ls06_track3.json` is `NO-GO / PARTIAL (10/12 GATES PASSED)` with `incompat_double_dissociation_confirmed` False, while the abstract, Table 7 caption and scorecard cite the "4.30x (5/5) XOR adaptation dissociation" as confirmation. An adapt ratio of 0.986 on XOR and 0.230 on compatible edits is at least as consistent with low plasticity. On Track 1 Gemma-3-1B, `adam_ufrx_forgetting_beats_both_4of5` and `all_core_h4_gates_pass` are both False.

**M4. Twin "behavioral parity" fails for individual ports while the gate passes on means** (l.298, 349, 374; abstract "$R^2 = 0.9652$"). Per-port SGD-twin $R^2$ minimum is 0.333 on Gemma-2, 0.943 on Gemma-3 (PSNR minimum 22 dB) and 0.258 on Z17; those ports stay in the averages.

**M5. The H2 "Deepity Cure (GO)" is not supported** (l.460-522; Tables 5, 8, qualitative; scorecard l.650). The audit is one rater, one seed, 16 items per arm, and the JSON records concept label, trigger tokens and arm in each row, so it is not blind to arm. The gate is at most 2/16 and all four audited arms score exactly 2/16 (Clopper-Pearson 95% interval about 1.6% to 38%); one more fail flips the verdict. The rubric passes fluency and not concept match: PASS rows include `c087_bookkeeping` for a sentence about cruise-ship crews and `c090_tax` for a Congress internet bill. On Matryoshka, ranks 1 to 4 are near-identical "river birds migrate … carrying seeds" sentences filed under four niches, so "valid occupied niches", the main metric of Tables 4, 5 and 8, counts SAE labels and not distinct meanings. Sentences produced by a base LM and filtered at NLL ≤ 4.2 are fluent by construction. "All three cure components are jointly required" (l.520, 650, 660) has no factorial support: the loose and tight arms differ in band, bank and lexicon together (audit A12, confirmed at `run_phase3b_deepity_cure.py:2574-2577`), and the text says "tightening $\nu_{\text{hi}}$ alone" although l.460 states that arm also uses the scrubbed bank. The EoT kill criterion that fired in Phase 3 (1.25x false-positive cut, 3/5, p_two = 0.69) was never retested. Required: at least two blinded raters, all seeds, concept match scored separately, inter-rater agreement, a factorial ablation, and deduplicated niche counts.

**M6. Mixed code states.** Tables 3 to 6 (Phases 2, 3, 3b) come from runs dated 12-06/07, before both remediation commits changed the observer, baselines, engine, mutator, encoder and diagnostics. Only Track 1, Track 3, the Track 2B MDL figures and the 5B/2B cross-family rows were re-run. The abstract's transfer numbers (Pythia 0.881, GPT-2 0.894; Table 6 Panel B, headed "strictly unseen") are from the pre-fix probe with a null-leakage defect that the author's own Wave C report documents. The tracked `outputs/phase1_track1/PHASE1_TRACK1_REPORT.md` contradicts Table 1 throughout; the manuscript's sources are in the untracked reverify folder.

**M7. Statistics.** n = 5; nothing reaches two-sided 0.05; well over 100 comparisons with no multiplicity control; bootstrap "excludes zero" beside p_one = 0.125 (l.374); seeds vary only the evolution RNG. The decoder-cosine "5/5" results in Exp. B (l.607-608) are near-static dictionary properties replicated across seeds. "Pre-registered kill criteria" (l.642) cite `00_MASTER_RESEARCH_PLAN.md`, which is not in the code repository or its history.

**M8. Negative results are under-reported.** The abstract omits the Track 2B NO-GO, Direct NEAT beating EFE, the SGD reversal, the Gemma-3 3/5, and EoT's null effect. It lists "symmetric closed-loop cascading exaptation" as a contribution although Cascading loses niches to Flat 0/5 at both horizons. H1's report verdict is `NO-GO / PARTIAL (KILL CRITERION TRIGGERED)` with the gate against ASAL k-NN also failed and undisclosed; ASAL k-NN ties or beats the full observer on effective rank, niches and Top-8. Table 3 reports "Winner KoLeo" (5/5) and not the gated Archive KoLeo (3/5). The explanation for Raw Unwhitened winning (l.423) is post hoc and runs against Theorem 1's prediction. "Substrate-Dep." and "Cured" relabel refutations.

**M9. Cross-family transfer has no discriminating null.** The "100% Deepity" Mad-Libs arm has a higher mean target z on Pythia than the cured arm (1.893 against 1.788), and in Track 2B the random AST null out-transfers the evolved arm (l.810). The p of 9.999e-5 is the 10,000-permutation floor.

### Minor concerns

Table 3 mis-bolds (Online-Whitened has the best Winner KoLeo and lowest mean V_EoT). Scorecard l.651 and l.630 say "swept 5/5" where the data give 4/5 and 3/5. Cone cosine is stated three ways (l.193, l.423, Table B1). Mutator operator names in l.460 differ from the code. In Table 6 Panel A, LoRA's Δ_target is negative in nearly every seed, so it never made the edit. No numeric values for the $\lambda$'s, $\tau$, $\alpha_{\text{jit}}$, RFF bandwidths, wrapper list, mutator prompts or audit rubric. Limitations (l.663) cover hardware and scale only. "Dense twins matching Gemma-3-1B" in the abstract should read "matching the evolved circuit".

### Audit findings mapped to the manuscript

| Audit | Manuscript claim affected | Survives? |
|---|---|---|
| A1 literals | Phase 3 gate numbers l.453-455, Table 4 | Numbers recomputed from run JSONs and match |
| A1/A10 rank join | 12.5% / 87.5% in l.520, Tables 5, 8, D1 | Join correct for shipped runs (16/16 text matches); fails on validity (M5) |
| A12 | "Tightening $\nu_{\text{hi}}$ alone", "jointly required" | No |
| A13 | 4.95x vs Pure Epistemic, 11.56x vs Fixed (l.453) | Differences real; attribution to the named factor no |
| A8, I10 | C1 parity l.298, 349, 374 | No per port |
| A9 | Table 1 provenance | Tracked report contradicts the manuscript |
| E2 | l.262 "tail NLL on all archive admissions" | False for the frontier pool in the code that produced the runs |
| E3 | Gemma-2 Matryoshka vs JumpReLU, Table 8 | Unresolved; error asymmetric across arms |
| E4 | Gate 1 isotropy (Table B1), l.205-211 | Confirmed on reading (`concept_curator.py:323`); isotropy in the operating distribution unverified |
| I2 | Table 6 Panel A, l.522, H5 | LoRA 0.00244 and its selectivity no; undiluted about 0.04 |
| I4 | Abstract "97.9%-99.4% vs 0.0% SGD"; l.364, 374, 551, 574 | No as verification |
| I5 | Operator description; lineage counts | Approximately (fallbacks 0.25% to 1.7%) |
| I8 | Table 1 Fact(r), l.376; Track 2B kill gate l.809 | Defined that way at l.298; the NO-GO diagnosis is confounded |

Not checked by this referee: no experiment run; figures; Tables 8, B1, C1, C2 beyond headers; proofs and bibliography.

## 4. Referee report: `p4_plasticity_frontier` (Paper 4)

The manuscript was revised after the audit (saved 13:41, after `dcc2d0f` at 11:49), so several audit items are now disclosed in the body. The tracked `outputs/p4_gemma3_1b/summary.json` and `outputs/p4_gemma2_2b/summary.json` are dated 12-08 and were scored by the pre-remediation scorer.

**Claims.** Task-adaptive SAE-atom grafts behind a trigger router give the best retention-versus-forgetting trade-off among continual editors on frozen Gemma-3-1B and Gemma-2-2B; free-residual writes pay a "dark-matter" penalty that a token-decay gate cures; block-structured UFR masks beat random sparsity in an unfrozen shared bank, with momentum SGD reducing forgetting. Five pre-registered hypotheses are reported, of which H1, H3 and H5 fail and H2 and H4 are partial, with four theorems offered as explanation.

**Recommendation: major revision.** The sampled table numbers match the artifacts, but the three mechanism claims in the abstract and conclusion are not isolated by the controls run, the scorecard is not reproducible from the artifacts or the current scorer, and the "no post-hoc revision" statement is false as of the 12-09 scorer changes.

### Major concerns

**M1. The scorecard matches neither the tracked artifacts nor the current scorer** (l.91, 512, 517, 536-538). P4-H4 on Gemma-2-2B is labeled "FAIL (live c3)" (l.536); both `summary.json` files, both generated reports and the remediated README say PARTIAL with no kill, and the current scorer cannot produce FAIL there (`p4_runner_core.py:4183-4184` requires `h4_kill`, none of whose clauses fires). Live overlap is 0.400 on Gemma-3-1B, which also fails `< 0.15`, yet that model is labeled PARTIAL. Under the current scorer H4 passes 1 of 3 criteria on Gemma-3-1B and 0 of 3 on Gemma-2-2B. Commit `dcc2d0f` changed the scorer after the results existed: H4 c3 switched from clean to live overlap (`:4132-4135, 4177`), the 4-token parity sub-criterion and its kill clause were removed from H2 (`:4026-4030`), and an excess-over-null requirement was added to H2 c1 and H5 c2 (`:4006, 4329-4335`). These respond to the audit and are post-hoc revisions. Required: regenerate `summary.json` with the committed scorer, make the table reproduce it, and add a dated "deviations from the registered plan" paragraph.

**M2. H4 criterion c3** (l.97, 462, 504, 506, 536-538). The registered text (`02_math_and_benchmark_plan.md:321`) specifies "Random Sparse > 85% vs. clean-gate UFR < 15%", the quantity audit F1 shows is fixed by mask topology. The manuscript says live overlap "fail[s] the pre-registered < 0.15 threshold" (l.504, 506), but the live quantity was never registered; the accurate statement is that the registered c3 is vacuous and an unregistered live analogue would fail. The live number has zero variance: exactly 0.4000 on all five Gemma-3-1B seeds and 0.3333 on all five Gemma-2-2B seeds, identical under Adam and momentum SGD, so n is effectively 1 per model. The mask invariant 0.0000 against 0.9551 is still listed under "Verified" (l.537), and l.504 says Suite C3 "confirms Theorem 4's structural mechanism directly inside both frozen LLMs" although mask percolation statistics involve no LLM.

**M3. "Dark matter causes overfitting and looping" is not supported by the paper's own tables** (abstract l.80; l.95, 349-355, 387, 528-530, 549, 555). The manuscript now concedes at l.387 that "an arbitrary direction already clears the pre-registered threshold", and the free-residual edit is slightly more aligned with the span than chance; the abstract still says free-residual writes "place 73.1%-84.8% of edit energy into SAE dark matter, causing negative test lift". An arm with no dark-matter energy also overfits: dynamic SAE m=256 on Gemma-3-1B has $\sin^2\psi_{256} = 0.003$ and lift −0.558 ± 0.194 (l.296). The Engels ratio is higher for the SAE-span arm than for the free-residual arm on Gemma-3-1B (7.16x against 4.84x; l.349-351), and the H2 criterion "Engels ≥ 1.8x" is met by the arm that writes nothing outside the span. Theorem 2 part 1's norm-efficiency prediction is not observed (ratio 1.31 against a predicted 1.9 on Gemma-3-1B; no saving on Gemma-2-2B). The missing control is a random 256-dimensional subspace graft with the same parameterization and router; without it, "SAE subspace containment acts as an inductive regularizer" (l.549) is indistinguishable from "any rank-256 constraint regularizes".

**M4. The forgetting-KL ratios conflate routing with write space, and the column mixes two quantities** (l.80, 93, 287-288, 334; `p4_runner_core.py:1883, 1908, 1929`). "Forget KL (T0-T5)" includes T0, the Suite A base-skill set, which is not an edited task:

| Arm | Forget KL, T0-T5 (reported) | Forget KL, T1-T5 (prior edits only) |
|:--|--:|--:|
| Gemma-3-1B, m=64, seed 42 | 0.0338 | 0.0032 |
| Gemma-2-2B, m=64, all seeds | 0.020-0.022 | 0.00017-0.00020 |

The reported column is mostly collateral KL on base-skill prompts. Prior-task forgetting is near zero by construction because prior modules and keys are frozen, so the "27.4x / 31.6x / 130x" ratios against always-on shared-weight PEFT measure freezing plus routing. Against the routing-matched free-residual KV arm the SAE-span advantage is 0 to 2.4 points FinT1 and 1.1x to 4.8x FgtKL. Required: separate T0 collateral and T1-T5 forgetting columns and router-gated per-task LoRA and LoReFT baselines.

**M5. Headline arm selected on the test split; plasticity is not higher than PEFT** (l.80, 93, 295, 303, 334, 524-526). The registered arm is `dyn_sae_m256`, which on Gemma-3-1B beats O-LoRA by +1.8 points on 4/5 seeds (p_one = 0.0625) with negative lift. The abstract reports m=64 on Gemma-3-1B and m=256 on Gemma-2-2B; a 96-prompt validation split exists (l.268) and is not used for selection. Current-task accuracy, the plasticity axis of the title, is lower than PEFT on Gemma-3-1B (0.374 against 0.383 to 0.389). Table 1 has no ungrafted-base row. "Breaking the frontier" and "cleanly breaks" (l.277) are not earned.

**M6. BF16 evaluation** (l.271, 609; `outputs/r2_verify_p3_p4/`). The seed-42 FP32 re-evaluation compares `final_forget_kl_t1_t5` while every table reports `final_forget_kl_t0_t5`, covers one seed and eight arms per model with no C2 arm and none of the baselines that supply the 70x to 130x ratios, and omits a maximum lift shift of 0.127 nats. In that run 57/343 and 94/343 calls disagreed pass-to-pass, 15 by at least 100 logits on Gemma-3-1B. BF16 rounding is deterministic, so differences of 100 to 1,761 logits between identical passes indicate a fault (threading or memory) and not precision, and training steps pass through the same tail. Required: find the root cause, then re-evaluate all arms and seeds under consensus or in FP32.

**M7. Pseudo-replication.** Several "5/5 seeds, p_one = 0.03125" results are five copies of one deterministic computation (paraphrase route recall SD 0.0000 to 0.0006; pair collision SD exactly 0, with `diff_sd_ddof1 = 0.0` reported at p = 0.03125). The test set is fixed across seeds (192 prompts, 768 scored tokens), so a 3-point gap is about 23 tokens. Roughly 40 one-sided comparisons, no multiplicity control.

**M8. Suite C3 does not test Theorem 4 part 3** (l.80, 254, 477-490, 506, 555). The theorem assumes $p_{\text{leak}} \in (0, 0.15)$; the measured leak is 0.33 to 0.40. The momentum-SGD gain is not specific to UFR: on Gemma-3-1B dense improves 5.0x and random-sparse 5.8x against 9.14x for UFR, and on Gemma-2-2B dense improves 2.2x, more than UFR's 1.51x. UFR against random-sparse under SGD on Gemma-3-1B is null (3/5, p_one = 0.28), and under Adam random-sparse has lower FgtKL than UFR (3.740 against 5.218). "Matched-plasticity" is one hand-picked learning-rate pair with no sweep.

**M9. The token-decay "cure" is the graft being switched off** (l.80, 95, 365-368, 387, 451, 555). With $s_0 = 3$ and $\lambda = 0.5$ the gate is below 0.05 by offset 10, so 48-token generation reverts to the base model after a 4-token prefix. No edit-persistence metric is reported past token 4. The pass metric is undefined, and the ungrafted base passes only 47.5% and 60.0% on 8 prompts per seed.

**M10. Pre-registration.** A dated plan exists (`Research/docs/research/2026-12-08-p4-plasticity-frontier/02_math_and_benchmark_plan.md`, committed locally at 12-08 12:18, about ten hours before the results) and its thresholds match the manuscript's; there is no third-party timestamp. The 70%, 68% and 78% targets came from the leaky seed-42 run and the leak was fixed after registration and before the run, so the H1 and H3 failures on absolute thresholds were foregone, which the manuscript says at l.91. The abstract compresses the failures to one clause; the title and conclusion read as success.

**M11. Baselines and task framing** (l.271, 300-304, 414-419). One learning rate per method, no sweep, no validation-based selection. PEFT arms carry a WikiText KL regularizer yet end at WikiKL 0.18 to 0.26. GRACE and WISE are in-house reimplementations with no fidelity check. The task is domain-format adaptation and not editing: train and test share no entity or continuation, every method caps near 40% on 4-token continuations, and no train-item efficacy is reported. Learning rates, LoRA rank, GRACE $\epsilon$, WISE settings and the fluency rule are absent from the text.

### Hypothesis criteria: plan, scorer, manuscript

| Item | Plan (`02_...plan.md:318-322`) | Scorer (`p4_runner_core.py`) | Manuscript |
|:--|:--|:--|:--|
| H1/H3 backward transfer | \|BWT\| ≤ 0.020 / 0.035 | `max(0, −BWT)` (`:3918, 4042`), more lenient | Not stated |
| H1 c1 | Monotone CurT1, 5/5 | Same (`:3932`) | l.334 describes it with FinT1 and lift; Gemma-2-2B 3/5 failure omitted |
| H1 c2 arm | `dyn_sae_m256` | `dyn_sae_m256` | Scorecard substitutes m=64 on Gemma-3-1B (l.525) |
| H2 c1 CurT1 | KV matches SAE and ≥ 78% | `≥ max(0.78, m256 − 0.005)` (`:4002`) | Failure not listed |
| H2 c1 null | None | sin² excess > 0 added (`:4006`), post hoc | sin² listed as "Verified" |
| H2 c3 and kill | ≤ 0.5 pp 4-token drop; kill if > 1.0 pp | Both removed (`:4026-4036`), post hoc | "4-tok parity structural" |
| H3 near-miss | Beat GRACE-loose, WISE, LoReFT, O-LoRA | All four (`:4085-4093`); WISE 1/5 on Gemma-2-2B | "Verified" list drops WISE (l.532) |
| H3 kill 4 | SAE-soft matches hybrid within 2 pp | Not implemented | Not mentioned |
| H4 c3 | Clean-gate UFR < 15% | Live overlap (`:4177`), post hoc | Calls live "pre-registered" |
| H4 verdict, Gemma-2-2B | n/a | PARTIAL | FAIL |
| H5 c1 and kill | Directional ≥ 4/5; kill on reversal | No H1-H4 FAIL; kill on any FAIL (`:4317, 4337`), stricter | Row lists only the coherence failure |
| H5 c2 | Coherence and +3 pp coverage | Both-above-null added (`:4329`), post hoc | Not disclosed |

### Minor concerns

The abstract's first sentence and l.87 state the leaky Paper 3 numbers (25.3%-26.1%, 681x-3,672x) as fact; the clean value here is 22.5% and 23.8% (l.277). The abstract says the leaky seed-42 diagnostic "confirms" 79.0%. Ranges for the same quantity differ across l.91, l.277, the abstract, l.664 and l.549, and "every continual method … 38%-41%" is false for WISE, GRACE on Gemma-3-1B and the authors' own arms. Three values for the Matryoshka m=64 cross-block operator norm (1.159 at l.655, 1.107 at l.542, 0.389 at l.622). On Gemma-3-1B the hybrid arm's FgtKL (1.113) is worse than O-LoRA (0.951) and the text omits it (l.449). Off-topic exact match of 92.5% sits beside "bitwise 0 outside trigger cone". The appendix "4/4 passed with planted negative controls" ledger (l.609-632) checks algebraic identities and simulations of the theorems' own recurrences; $\gamma_{\text{AR}}$, $L_{\text{tail}}$, $\beta_M$ and $\cos\theta(D_8; g_t)$ are never measured on the real models. The words "honest", "candid", "cleanly" and "slashes" recur.

### Audit findings mapped to the manuscript

| Audit | Status in the manuscript | Survives? |
|:--|:--|:--|
| F1 | Partly remediated: relabeled "static structural mask invariant" (l.504, 537, 97) | The c3 pass does not; the invariant must leave "Verified"; the Gemma-2-2B "FAIL" is unsupported |
| F2 | Disclosed with a seed-42 re-check (l.271) | Not established (M6); Top-1 rankings among re-checked arms survive |
| F3 | Null reported in the body (l.387); abstract and conclusion keep the raw claim | The causal dark-matter claim does not |
| F4 | Disclosed with a dagger (l.398) | As disclosed; better to remove the cells |
| F5 | Disclosed as structural (l.387); copied rows still printed (l.409, 424) | Parity no longer scored; conclusion wording and preflight "PASS" row should go |
| F6 | Reused as a labeled memorization contrast (l.80, 664-686) | As contrast only; "confirms" should go |
| F8 | README wording not repeated; 0.717x reversal now reported (l.538) | Failed sub-criteria under-listed for H1 to H4 |
| F9 | Same kind of check presented as verification (l.609, 614, 622) | No as evidence |
| F10 | Repeated as PASS (l.654) | Keep only the calibrated value |
| F12 | Repeated (l.271) | "Resolved" overstates for unverified fallbacks |
| F13 | Metric used and undefined | Define the rule |

Not checked by this referee: proofs beyond spot arithmetic; literature and bibliography; figures; nothing was re-run; baseline implementations were not read.

## 5. Novelty, citations and falsifiability across the series

The reviewer read abstracts, introductions, related work, scorecards, discussions and selected results paragraphs of all four manuscripts, the master plans under `Research/docs/research/`, and retrieved the primary sources named below. No fabricated bibliography entry was found; the defects are wrong author names, wrong venue years, and papers cited for claims they do not make. P1 is `efe_picbreeder`, P2 `llm_efe_picbreeder`, P3 `ufr_adapter_grafting`, P4 `p4_plasticity_frontier`.

### 5a. Novelty

| Paper | Claim (line) | Verdict | Closest prior work |
|---|---|---|---|
| P1 | "We introduce EFE-Picbreeder … replaces human selection with an online Bayesian observer" (l.75, 84) | Needs narrowing. Replacing Picbreeder's human selector with a foundation model was done by Earle et al.; P2 cites it and P1 does not. Narrowed: "the first Picbreeder automation whose selector is a closed-form posterior-variance score over frozen encoder embeddings, as opposed to a prompted VLM judge or k-NN novelty." | Earle et al. 2026, arXiv:2605.23908; ASAL, arXiv:2412.17799 |
| P1 | "exact Bayesian observer separating epistemic novelty from spatial-jitter instability" (l.95); Eq. `rff_bald` (l.172) | Anticipated in form. The score $\psi^\top \Sigma \psi$ with $\Sigma^{-1} = \lambda I + \sum \psi\psi^\top$ under Sherman-Morrison updates is the elliptical bonus of Henaff et al. (confirmed in their section 4.1). Dividing curiosity by an aleatoric-variance estimate is Mavor-Parker et al. Neither is cited. | Henaff et al., arXiv:2210.05805; Mavor-Parker et al., arXiv:2102.04399 |
| P1 | "prove Loewner-monotone posterior contraction … precluding limit cycles" (l.75, 179) | Textbook for the monotonicity; the step to "precluding limit cycles" is not derived | Standard BLR/GP results |
| P1 | "induces compact UFR circuits without human feedback" (l.550); title | Anticipated in part and under-controlled. Earle et al. App. C.1 replicate the Kumar et al. internal-representation analysis on machine-selected NEAT CPPNs and name the NEAT-versus-fixed-topology-SGD confound that P1 leaves open. | Earle et al. 2026 |
| P2 | "untested Frozen FER-Teacher → UFR-Student quadrant" (l.93, 110, 115); plan "0 published papers" | Needs narrowing. The quadrant is defined by project-coined labels; Earle et al. occupies it in vision, and P2's Table 1 (l.126) lists that work as "Weight UFR/FER: No", which their App. C.1 contradicts. Narrowed: "no prior work uses LLM residual or SAE features as the selection signal for evolving a separate student network and then audits the student's weights." | Earle et al. 2026; Lehman & Stanley, arXiv:2611.11020 |
| P2 | Bandpass naturalness floor plus SAE-feature maximization over evolved text (l.84) | Needs narrowing | Thompson et al., "Fluent dreaming for language models", arXiv:2402.01702 (not cited) |
| P3 | "None of these methods evolve a single shared-weight sparse nonlinear circuit inside a curated SAE span or evaluate continual weight-space forgetting" (l.108) | Needs narrowing. What remains after the priors is the NEAT-evolved DAG, which P3 shows is matched by a random sparse mask. | SAE-SSV, arXiv:2505.16188; RILKE, arXiv:2511.20892 (neither cited); SAILS, arXiv:2512.23260 |
| P4 | "None of these editors constrain residual writes to pretrained SAE concept subspaces, quantify the dark-matter generalization-fluency trade-off, or compare unfrozen block-structured UFR against matched-edge random sparsity" (l.106) | Needs narrowing. A three-way conjunction is novel by construction; block-diagonal task masks are classic parameter isolation. | RILKE; SCAN, arXiv:2603.15226 (not cited); MicroEdit (EMNLP 2025); Engels et al., arXiv:2410.14670 |
| P4 | "establishes the strongest six-task generalization-retention frontier on both architectures" (l.93) | Not supported: the arm is chosen per model after the data | n/a |
| Series | FER/UFR as an established dichotomy; "frozen, internally FER LLM" (P2 l.84) | Not supported at that strength. Kumar et al. call theirs a position paper on single-image CPPN regression; no cited source shows LLMs have FER in their sense. | Kumar et al., arXiv:2505.11581 |

Searches were four generic queries plus targeted retrievals, so absence of a prior for the NEAT-plus-SAE-span conjunction is a limited search result.

### 5b. Citations

Sampled: P1 24 of 24 entries (3 retrieved, 21 pre-2024 classics checked from memory); P2 23 of 85 (9 retrieved); P3 13 of 80 (all retrieved); P4 15 of 76 (all retrieved). Every `\cite` key resolves and every bib entry is cited in all four papers.

| Bib | Key | Problem |
|---|---|---|
| P2 | `luo2026rcd` | Authors wrong: bib "Luo, Wei and Tang, Jing"; arXiv:2612.03091 lists Wenshui Luo, Jialiang Tang, Jie Yang, Chen Gong |
| P2 | `barinpacela2026ood` | Authors wrong ("Valentina", "Camacho, Ignacio"); the paper lists Vitória Barin-Pacela and Isabela Camacho. P4's `barinpacela2026stop` has the correct names for the same paper |
| P2 | `li2025saeillusion` | First author is Aaron J. Li, not "Alexander J." (arXiv:2505.16004) |
| P2 | `choudhury2026bedllm` | First two authors are Deepro Choudhury and Sinead Williamson (arXiv:2508.21184) |
| P2 | `peng2025saeunknowns` | Venue year: bib says ICML 2025; the arXiv listing gives ICML 2026 |
| P2, P3 | `engels2024darkmatter` | Second author given two ways; venue differs between the two bibs |
| P3, P4 | `qiao2026mbf` | "ICLR 2026" not confirmed (unverified, not shown wrong) |
| P2 | `earle2026vlmpicbreeder` | Cited for "prompted judges collapse into auto-sycophancy without ad-hoc memory truncation" (l.107); the paper finds mode collapse at zero context and offers auto-sycophantic loops at long context as a possibility. P2 l.421 and l.649 then call the author's own text-space LLM-judge arm "live VLM-Picbreeder collapse" |
| P3, P4 | `shai2026factored` | Cited for "Pretrained transformers naturally factor … into approximately orthogonal linear subspaces of their mid-to-late residual stream" (P3 l.93, 117; P4 l.112); the paper trains transformers on synthetic processes (abstract only read) |
| P3, P4 | `engels2024darkmatter` | Overstated: "irreducible nonlinear dark-matter cross-entropy tax" (P3 l.111) and "a substantial fraction of SAE reconstruction error lies in a nonlinearly structured complement" (P4 l.109). Engels et al. report most error norm is linearly predictable, and their dark matter is SAE reconstruction error on natural activations, not the orthogonal complement of a chosen atom subspace |
| P2 | `kumar2025fer`, `lehman2026ufr` | Cited as establishing that SGD-trained LLMs form FERs that "forget catastrophically during localized updates" (l.91); neither tests a language model |
| P1-P3 | `lehman2026ufr` | "UFR+X" names two constructions: Lehman & Stanley add trainable GELU neurons with near-zero outgoing weights; the series uses a dense port with exact-zero off-support weights. The Adam-versus-SGD "awakening" account is absent from the cited paper |
| P3 | `wang2025sails` | "constrains static LoRA safety updates to an SAE subspace" (l.111); the abstract says the subspace initializes the adapters |
| P1 | missing | EoT (Athalye et al. 2018), the KoLeo estimator and the Vendi score are used without a source; Earle et al. 2026 is absent |

### 5c. Falsifiability and framing, most serious first

**1. P3's forgetting ratios compare an arm that did not move, on a different split, against mis-specified baselines** (critical; P3 l.84, 99, 536, 538, 568). Forgetting KL is the divergence between an arm's logits at two times, so an adapter that does nothing scores zero and wins by an unbounded ratio; the test has no power against "the graft is inert" (Mayo 1996). Fix: forgetting at matched current-task lift with every arm on the same split, base accuracy beside every arm.

**2. P4's "SAE dark matter" result is at the isotropic null, the term is overloaded, and "causing" is unearned** (critical; P4 l.80, 95, 528, 549, 555). Line 95 reports the isotropic expectations as 77.8% and 88.9%, so the measured 73.1% and 84.8% are slightly below what a random direction gives. "Dark matter" in Engels et al. is SAE reconstruction error on model activations and here means "not in the span of 256 selected decoder atoms". The registered thesis was that free-residual writes are more norm-efficient; that failed, and the manuscript now reads the opposite sign as a "dual penalty". A mechanism credited under either sign forbids nothing.

**3. Across the series "UFR" reduces to sparsity or to a mask chosen by hand** (critical). P1 compares EFE-evolved NEAT CPPNs only with dense SGD twins and has no arm measuring novel-map counts or forgetting for CPPNs evolved under the other selectors or random selection. P2's registered H4 kill clause is "OR Fixed-Goal evolution matches UFR", and the Track 1 table reports Fixed-Goal on one metric only. P3 concedes "a matched-sparsity random mask matches sparse-DAG retention". P4 defines UFR as a block-diagonal mask with one block per task (l.241), which is experimenter-specified parameter isolation. Fix: selector-ablated NEAT controls in P1 and P2; rename the arms "sparse-DAG" and "block-diagonal" in P3 and P4.

**4. P2 scores two triggered kill criteria as "Partial" and "Cured (GO)" and changes a registered test without saying so** (high; P2 l.649-653, 423, 460, 520, 846; plan `2026-12-06-llm-latent-picbreeder/00_MASTER_RESEARCH_PLAN.md` l.317-321). H1's registered kill is "Frozen fails to beat Raw on eRank+KoLeo (≥4/5)" and Raw Unwhitened beats Full Frozen 5/5 on archive Gram effective rank (l.423). H2's registered kill is "> 15% of Top-16 elites … Deepity" and the result was 16/16; the cure was then built to pass that test and reached 2/16 on one seed (Worrall's use-novelty criterion gives it no confirmation). H5's registered probes were Llama-3.2-1B and Qwen2.5-1.5B; the manuscript uses Pythia-160M and GPT-2 and does not mention the substitution.

**5. "Pre-registered" has no dated independent registration** (high; P3 12 mentions, P4 16 mentions). The plans are commits in a private vault: P2 plan 12-06 14:07, first results 16:25 the same day; P3 plan 12-07 14:33, results 12-08 00:40; P4 seed-42 diagnostic 12-08 11:17, plan 12:18, split-replacing remediation 15:21, five-seed results 23:39. The P4 thresholds were anchored on the diagnostic the manuscript later calls a memorization run, the benchmark changed after locking, and the failures are assigned to the benchmark and not the hypotheses (a Duhem-Quine absorption). Fix: cite the plan commit and time, write "pre-specified in a private plan", and label everything after the P4 split change as exploratory.

**6. Criteria the code audit found unfalsifiable by construction appear in the manuscripts as evidence** (high).

| Audit ID | In manuscript? | Where |
|---|---|---|
| I4 (Adam awakening fraction) | Yes, as headline evidence | P2 abstract l.84, l.374, l.652; P3 abstract l.84, l.99, 544, 565 |
| G6 (P3-H1 Gemma-2 rule) | Yes | P3 l.369, 556 |
| F3 (dark-matter thresholds) | Yes, partly disclosed | P4 l.95, 528; abstract omits the null |
| F1 (P4-H4 c3) | Yes, relabeled | P4 l.97, 537, still under "Verified" |
| F5 (4-token parity) | Yes, partly disclosed | P4 l.95, 529; conclusion l.555 presents it as a finding |
| A1 (Phase 3 hand-labeled audit) | Indirectly | P2 l.650, 846 |
| F9 (Theorem 1 bound flag) | Not located in the body | Appendix ledger l.607-634 not read by this reviewer |

**7. P1's Active Inference vocabulary does no inferential work** (high; P1 l.86, 162, 172, 209, 230, 550). The regression target $Y$ is introduced as a "predictive probe" and never observed; the update and the score contain only inputs, so the "information gain" is the ridge leverage of a candidate relative to past winners, weighted by a jitter variance. The EFE decomposition at l.209 is displayed and not computed: selection is a z-scored weighted sum with hand-set $\lambda$ and a Boltzmann temperature, "ambiguity" enters as a divisor and not an expected entropy, and "pragmatic risk" is a CLIP log-sum-exp contrast and not a KL to a preference distribution. Deleting "Active Inference", "Expected Free Energy" and "observer" changes no equation or result. The correspondence is interpretive and is written as a reduction. Fix: describe the selector as a heteroscedastic elliptical novelty bonus and state that the EFE reading is an interpretation.

**8. P1's headline diversity metric is close to its own objective** (medium; l.75, 280, 179-181, 282). The selector rewards distance from past winners under an RBF kernel on DINOv2 embeddings and the headline metric is KoLeo spacing of winners in DINOv2 space; the 10.93x win over pixel surprisal, a selector that never sees DINOv2, has little severity. Fix: lead with a metric in an encoder the selector never used, and retitle Proposition 1 "monotone posterior contraction".

**9. Each paper is the authority for the next paper's premise** (high; P2 l.91, 107; P3 l.93; P4 l.87). P1's own forgetting result is non-significant at n=3. P4 quotes "681x–3,672x" for P3 where P3 now reports "499x–8,221x", and the former figure is the pre-remediation one.

**10. Status-inflating verbs** (medium): "corroborating" on p = 0.75 at n = 3 (P1 l.75); "rules out" (P1 l.333); "a principled autonomous replacement for human selection" with no human baseline (P1 l.550); "proving … jointly mandatory" with one combined arm (P2 l.650); "proving that weight-level structural sparsity … accounts for most of the observed stability" (P3 l.544).

### 5d. Abstract versus results

P1: partly. The exploration paragraph is fair; the UFR paragraph reports "216x" for one object and omits the mushroom reversal. P2: no. "Two refutations" sits in a subordinate clause, hides that they are of the paper's own H1 and H2, and inverts the first (the raw baseline won). P3: no. The abstract says all five hypotheses are reported "without revising kill criteria" and never states the outcome (H4 and H5 refuted on both models, H1 on Gemma-3, H2 on Gemma-2). P4: no, although its body is the most forthcoming of the four; the abstract recasts three failed hypotheses as "three reproducible mechanisms" and omits the random-direction null. In all four, negative results appear without numbers or seed counts while positive ones carry both.

Not checked by this reviewer: most tables and appendices; mathematical correctness; about 60 bib entries each in P2, P3 and P4; 2026 venue claims; the literature dossiers in the plan folders.

## 6. Mathematics across the four manuscripts

The checker read the theory sections and proof appendices of all four files. The Bayesian-linear-regression algebra, the Fisher/KL bound, the radial-cap geometry and the Adam step algebra are correct. Five statements are wrong as written, about fifteen need a hypothesis the text does not state, and about a third of the numbered "theorem" items are identities, Cauchy-Schwarz, or properties true by construction. One CPU script (2 threads, a few seconds) produced the numerical values quoted. Standard results are cited from memory and were not re-read.

Classification: **C** correct as stated; **H** correct with a missing hypothesis; **T** true but trivial, tautological or definitional; **W** wrong; **N** not checkable from the text; **I** interpretive correspondence presented as a result.

| # | Paper | Label | Line | Statement | Class | What must change |
|---|---|---|---|---|---|---|
| 1 | P1 | Eq. (3) BALD | 160-172 | $I = \tfrac12\log(1+\psi^\top\Sigma\psi/\sigma^2_{\text{alea}})$ | C per output, H | Eq. (1) defines $I(Y;\Theta\mid z)$ with $Y\in\mathbb{R}^m$, which is $m$ times Eq. (3); say "per output" or carry the factor |
| 2 | P1 | Woodbury | 174-175 | Precision and covariance updates | C | None |
| 3 | P1 | Prop. 1 | 179 | Loewner monotonicity; "precluding limit cycles" | C; W for the last clause | Delete the clause or state and prove a no-revisit property |
| 4 | P1 | Prop. 2(1) | 198 | Cluster variance bound | C in the exact-kernel limit, H for finite $p$ | The $O(p^{-1/2})$ remainder is asserted, not derived |
| 5 | P1 | Prop. 2(2) | 199 | Larger jitter variance lowers BALD | T plus an empirical premise | Demote to a remark |
| 6 | P1 | Remark 1 | 610 | $K$-ensemble mutual information ≤ $\log K$ | C | None |
| 7 | P1 | Eq. (10) | 616 | Moment-matched bound on ensemble BALD | C as an upper bound | State that a bound above $\log K$ is not the ensemble's mutual information |
| 8 | P1 | Eq. (6) EFE | 209 | $G$ = −novelty + ambiguity + risk | N, I | $Y$ is never observed and the ambiguity term is absent from the score |
| 9 | P1 | RFF map | 165-170 | Approximates the multi-scale RBF kernel | C in expectation | $\lVert\psi(z)\rVert^2 = 1$ only in expectation |
| 11 | P1 | Text | 282 | z-scoring "preserves relative novelty ranking" | T, misleading | An affine map preserves the RFF ranking trivially and cannot restore the exact-kernel ranking |
| 13 | P2 | Thm. 1(1) | 199 | $\lambda_1(K) \ge n(1-\bar\kappa\epsilon)$; effective-rank bound | C, H | Non-vacuous only if $\bar\kappa\epsilon\log n \ll 1$; conflicts with quantile-calibrated bandwidths (l.182) |
| 14 | P2 | Thm. 1(2) | 200 | Variance bound | C in the exact-kernel limit, H | State the kernel limit |
| 15 | P2 | Thm. 1(3) | 201 | Rogue/semantic distance split "causing BALD to chase rogue variance" | T plus an unproved clause | Pythagoras; the causal clause is not derived |
| 16 | P2 | Eq. (5) | 207-211 | Whitening norm bound; $z$ on the sphere | C; H | With $\epsilon_{\text{norm}} > 0$, $\lVert z\rVert < 1$. "Ledoit-Wolf" in the abstract is a fixed ridge at 0.1·median eigenvalue |
| 17 | P2 | Thm. 2A | 217 | Monotone BALD; "exact infinite memory" | C; I | Replace with "exact sufficient statistic of the $p$-dimensional model" |
| 18 | P2 | Thm. 2B(i) | 218 | Online re-whitening strictly increases BALD of a saturated winner | H; W if read universally | State as an existence result |
| 19 | P2 | Thm. 2B(ii) | 218 | No congruence transports $\Lambda_t$ | N, proof incomplete | Exhibit two histories with equal $\Lambda_t$ and unequal re-whitened precision, or retract |
| 20-24 | P2 | Thm. 3(1)-(5) | 232-240 | SAE-score failure modes | C/H, C, C, I, C | Part 4 contains no inequality |
| 25 | P2 | Text | 226 | Max-pooling "length-hackable as $\Theta(\log L)$" | H, unproved | Holds for independent exponential-tailed tokens only |
| 26 | P2 | Prop. 1 | 251 | $\tanh(a/s^+)$ invariances; "eliminating all five failure modes" | T; W for the last clause | Modes 1, 3, 4 are not addressed by the proposition |
| 27 | P2 | Prop. 2 | 270 | View-variance identities | C, H, C | The middle equality needs the exact-kernel feature map |
| 28-30 | P2 | Thm. 4, Prop. 3 | 279-289 | EoT ratio; zero-gain identity; archive monotonicity | T/H, C/T, N/T | None warrants "Theorem" |
| 31 | P2 | Prop. 4 ("Prop. 6" in the figure, l.386) | 300 | Adam step 1 is $\pm\eta$, step 2 is $0.744\eta$ | Algebra C, H | "100%" is not implied; see below |
| 33 | P2 | Table 9 preamble | 712 | "confirming every analytical prediction to machine precision" | Inflated | Two rows are simulations and a 200-trial bound check |
| 35 | P3 | Thm. 1(1) | 205 | $\Delta h \in \mathcal{S}_D \cap \bar B_R$ | T, C | Containment is "a multiple of $Dc$ lies in $\operatorname{col}(D)$" |
| 36 | P3 | Thm. 1(2) | 206 | Norm, angle and direction bounds | C, H | Attainment needs $\Delta h^* \in \mathcal{S}_D$; RMSNorm gain omitted |
| 37 | P3 | Thm. 1(3) | 207 | "cutting expected squared interference by $d/K$" | T, C, W | True only as a worst case over admissible grafts |
| 38-40 | P3 | Thm. 1(4), Lemma 1, Thm. 2(1) | 208-238 | Cap Jacobian; $\lambda_{\max}(\operatorname{diag}(p)-pp^\top) \le \tfrac12$; KL ≤ $\tfrac14\lVert\Delta z\rVert^2$ | C | Cite Böhning (1992) for the lemma |
| 41 | P3 | Thm. 2(2) | 239 | Dormant gate gives KL ≡ 0 | C, T, H | The content is the assumption that the gate separates inputs |
| 42-45 | P3 | Thm. 3, Eq. (11) | 271-284 | Observer bounds; adjoint | C (one T) | Constant 3/2 can be 1 |
| 46 | P3 | Thm. 4(1) | 292 | Disjoint sub-circuits give zero forgetting KL | H | Needs channel $j$ inside the deadzone on $\mathcal{D}_k$ at every step, and no decoupled weight decay |
| 47-48 | P3 | Thm. 4(2)-(3) | 293-294 | Adam awakening; SGD cascade | C given qualifiers | Zero-initialized moments, no weight decay |
| 49 | P3 | Thm. 4(4) | 295 | Entangled edits "lift forgetting" | I | A nonzero gradient is shown; no inequality follows |
| 50 | P4 | Thm. 1(1) | 171-175 | Linearized margin bound | C, H | At the paper's $\rho = 1.0$ the ball contains the origin |
| 51 | P4 | Thm. 1(2) | 176 | $\cos^2\theta \sim \mathrm{Beta}(r/2,(d-r)/2)$; tail bound | C; proof typo at l.576 | This is the isotropic null, not a property of the dictionary |
| 52 | P4 | Text | 190, 277 | Part 2 "explains" the eight-atom ceiling; plateau "validates" Thm. 1 | W (non sequitur) | See below |
| 53 | P4 | Thm. 1(3) | 177-181 | Nested spans; Gram-Schmidt gain | T | Holds for any ordering |
| 54 | P4 | Thm. 1(4) | 182-186 | $\lVert D_j^\top D_i\rVert_2 \le \sqrt{m_i m_j}\,\mu_{ij}$ | T, vacuous at the stated sizes | See below |
| 55-56 | P4 | Identity; Thm. 2(1) | 195-210 | $\cos^2\psi+\sin^2\psi = 1$; norm ratio $1/\cos\theta_m$ | T | A definition and a one-constraint minimum-norm solution |
| 57 | P4 | Thm. 2(2) | 211 | $\lVert h' - \hat h(h')\rVert \ge \lVert\Delta h_\perp\rVert - \epsilon_0\lVert h\rVert$ | W | Counterexample below |
| 58 | P4 | Thm. 2(3) | 212-219 | "Permanent floor", "diverges"; decaying KL bound | W, C (geometric sum), W | $\tilde h$ is never defined |
| 59-61 | P4 | Thm. 3 | 232-234 | Recall bound; union bound; dormant KL | H, C/H/T, T/H | The recall bound does not cover the firing rule at l.226 |
| 62-64 | P4 | Thm. 4 | 247-254 | $O(\rho^2)$ forgetting; conduit probability 0.9459; Adam versus SGD on leaks | C as a bound; C for Bernoulli masks, H; heuristic | See below |
| 65 | P4 | Text | 387 | Measured $\cos\psi_{256}$ against the isotropic null | Null acknowledged | A residual causal clause is unsupported |

### Arguments for the items classified wrong

**P1 Proposition 1, "precluding limit cycles".** Take $p = 2$, two candidates with orthonormal features $e_1, e_2$, $\lambda = 1$, $\sigma^2 = 0.05$, and select the argmax each step. The selection sequence alternates $0, 1, 0, 1, \dots$ indefinitely (executed) while every hypothesis of the proposition holds and $\Sigma$ contracts at each step. Loewner monotonicity bounds each fixed point's variance by its own past value; it does not order two points against each other, and the within-generation z-score of Eq. (5) removes the absolute decay the argument relies on. What is proved is that a visited point's variance never recovers.

**P2 Proposition 1, "eliminating all five failure modes".** Parts (i) to (iii) address the gauge mode and the missing z-score. After $\tanh$, a structural latent near 1 against a semantic latent at 0.5 still has softmax ratio $e^{10}$ at $\tau = 20$, duplicates still add $\tau^{-1}\log m_c$, and the zero-floor terms remain. Those modes are handled, if at all, by curation stages outside the proposition.

**P3 Theorem 1(3), the $d/K$ reading.** For any fixed $\Delta h$ and isotropic $w$, $\mathbb{E}\langle w,\Delta h\rangle^2 = \lVert\Delta h\rVert^2/d$, independent of whether $\Delta h$ lies in $\mathcal{S}_D$ (executed at $d=1152$, $K=8$: in-span $8.57\times10^{-4}$, generic $8.61\times10^{-4}$, $1/d = 8.68\times10^{-4}$). A fixed graft gets no reduction relative to any same-norm perturbation; the factor $d/K$ is correct only for the supremum over admissible grafts against the unconstrained ball. The baseline "leakage" figures (LoReFT 0.9966, soft prompt 0.9869) sit at the random-direction value $1 - K/d$ and show only that those methods are not confined to the span. The theorem needs neither orthonormal nor unit-norm atoms. A statement that would need orthonormality, namely that writing along $\hat d_k$ leaves the readout of atom $j$ unchanged, is not in the paper, although l.544 reads as if it were; with $\mu(D) < 0.25$ that cross-talk is up to 0.25 per unit amplitude.

**P4 Theorem 2(2).** In $\mathbb{R}^2$ with SAE atoms $e_1, e_2$, zero decoder bias and a JumpReLU threshold of 0.9 on atom 1, let $h = e_1$, so $\hat h(h) = e_1$ and $\epsilon_0 = 0$. Let $D_m = \{e_2\}$ and $\Delta h = -0.8 e_1$, so $\Delta h_\perp = -0.8 e_1$. Then $h' = 0.2 e_1$ is below threshold, the active set at $h'$ is empty (trivially orthogonal to $\Delta h_\perp$), and the residual is $0.2$ against a claimed lower bound of $0.8$. The proof bounds the projection residual of $h$ against the support active at $h'$ by $\epsilon_0\lVert h\rVert$, but $\epsilon_0$ controls the residual against the support active at $h$. The corrected hypothesis is $\Delta h_\perp \perp \operatorname{span}(D_{\text{act}}(h) \cup D_{\text{act}}(h'))$, which is non-generic for a 16k-atom overcomplete dictionary.

**P4 Theorem 2(3).** The recurrence $\delta_{s+1} \le \gamma\delta_s + \alpha_{s+1}\eta_\perp$ is an inequality and yields only upper bounds; "leaves a permanent floor" and "diverges for $\gamma \ge 1$" are lower-bound claims, and $\delta_s \equiv 0$ satisfies the recurrence. The decaying KL bound uses only the current position's injection: with a KV cache, positions injected at full gate remain visible to attention. For $T_{\text{tail}}(h_1,\dots,h_s) = W \cdot \tfrac1s\sum_{t'} h_{t'}$, a perturbation at position $s_0$ gives $\Delta z = W\Delta h_{s_0}/s \neq 0$ at every later $s$, while the claimed bound decays as $e^{-2\lambda(s-s_0)}$. The right-hand side should be $\tfrac14 L^2\rho^2\sum_{t'\le s}\alpha(t')^2\lVert h_{t'}\rVert^2$ under teacher forcing.

**P4 l.190 and l.277.** Theorem 1 part 2 describes the null in which curated atoms carry no information about the task gradient, so it "explains" the eight-atom ceiling only if the curated atoms are no better aligned than random directions, which requires a measured $\cos\theta(D_8; g_t)$ and contradicts the purpose of curation. Part 1's linearized optimum is $\rho\lVert h\rVert\lVert Pg\rVert$, linear in $\rho$, so a plateau when $\rho$ rises from 0.25 to 1.0 is not predicted by the theorem.

### Arguments for selected hypothesis gaps

**BALD (rows 1, 8).** $\Lambda_t$ does not depend on any observed $Y$, so the observer is a kernel leverage score on the selection history and not regression on data. For a batch $S$, $I(Y_S; w) = \tfrac12\log\det(I + R^{-1/2}\Psi\Sigma\Psi^\top R^{-1/2}) \le \sum_{i\in S} I_i$, with equality iff $\Psi\Sigma\Psi^\top$ is diagonal; P1 scores all winners at $\Sigma_t$, so near-duplicates are over-credited, which P2's rank-1 downdates remove.

**P1 Prop. 2(1) (row 4).** At about 341 features per scale, $p_\ell^{-1/2} \approx 0.054$, the size of the leading term's scale $\sigma_0^2 = 0.05$, so the asserted remainder is not negligible. A direct finite-$p$ argument avoids it: $|\cos a - \cos b| \le |a - b|$ gives $\lVert\psi(u)-\psi(v)\rVert^2 \le \tfrac{1}{|\mathcal{L}|}\sum_\ell \tfrac{2}{p_\ell}\sum_r(\omega_r\cdot(u-v))^2$.

**"Exact GP" and memory.** P1 l.98 ("exact $p$-dimensional online Bayesian linear regression in RFF space … finite-rank memory") is correct; l.95, 86, 198 and 608 are not. P1 acknowledges the $N \gtrsim p$ regime with measurements (l.282, 556). P2 Thm. 2A claims "exact infinite memory" and P2 never mentions the regime, although its 150-generation suites can exceed $p$ winners.

**P2 Thm. 1(1) (row 13).** With cosines in $[0.89, 0.99]$ and $\bar\kappa = 2.774$, $\bar\kappa\epsilon \approx 0.31$, and the effective-rank bound at $n = 2{,}400$ is about 20 and not 1. Under quantile-calibrated bandwidths the hypothesis $\epsilon \ll \ell_{\min}^2$ fails by construction.

**Adam awakening (rows 31, 47, 64).** Under the PyTorch convention the first step is $\eta g/(|g|+\epsilon)$ and the second, with $g_1 = 0$, is $\eta\sqrt{1+\beta_2}/(1+\beta_1) = 0.7441\eta$. Missing hypotheses: $|g| \gg \epsilon$, zero-initialized moments, no coupled L2 term, and a nonzero presynaptic activation. A fully unused unit with zero incoming and outgoing weights and $\sigma(0) = 0$ never wakes under any optimizer. The $\pm\eta$ first step applies to every weight with nonzero gradient, on-support included, and "matched learning rate" between Adam and SGD is not matched effective step. In P4 Thm. 4(3) the Adam step on a leak is $\Theta(\eta)$ only if the leaked gradient has consistent sign in every minibatch; with intermittent leakage it is $\eta\sqrt{p_{\text{leak}}}$.

**P4 Thm. 1(1) at $\rho = 1$ (row 50).** The ball of radius $\lVert h\rVert$ contains the origin, where the pre-RMSNorm tail is not $C^2$ without a stabilizer, so the standing assumption fails or the constants make the bound vacuous. P3's guarantees at $\rho \le 0.25$ degenerate to 0 at $\rho = 1$ and are imported into P4 without restating their range.

**P4 Thm. 1(4) (row 54).** The combined cosine bound is below 1 only if $\mu_{ij} < \sigma_{\min,i}\sigma_{\min,j}/\sqrt{m_i m_j}$, which is $1/64$ at $m = 64$. For random unit atoms at $d = 1152$, $m = 64$ the checker measured $\mu = 0.115$ and a bound of 7.36 against a true largest principal-angle cosine of 0.46. The verification table's "Matryoshka 6×64 op 0.389" is at the random-atom level (0.479 measured for random blocks).

**P4 l.387 (row 65).** For a single direction the null SD of $\cos^2$ at $m = 256$, $d = 1152$ is 0.017, so 0.269 against 0.222 is distinguishable from chance but small. "Consistent with Theorem 2" is empty because the identity holds for every vector.

### Statistics

The floors 1/32 one-sided and 1/16 two-sided at n = 5 are stated correctly in all four papers, and at n = 3 the two-sided floor is 0.25. No two-sided test can reject at 0.05 with n = 5, so every "p = 0.0625" restates "5/5". None of the papers mentions a multiplicity correction; floor-level p-value mentions number 21 in P1, 6 in P2, 84 in P3 and 5 in P4. "Statistically indistinguishable" (P1 l.280, p = 0.75) is an equivalence claim from a test that cannot reject. The percentile bootstrap on five paired differences excluded zero in 15.8% of null trials (4,000 trials): with probability 1 given a 5/5 sign pattern, 28% given 4/5, and 1.2% given 3/5. P2 l.374 reports 3/5 with p_one = 0.125 and a CI of [−0.0027, −0.0001]; P1 l.394 reports "4/5, CI excludes 0".

### Notation inconsistencies

$\hat\sigma^2_{\text{alea}}$ is embedding-space jitter variance in P1 and the RKHS view variance in P2 and P3, differing by a factor up to $\bar\kappa = 2.77$ at equal $\alpha_{\text{jit}}$. $I_t(o;\theta)$ is defined for $Y \in \mathbb{R}^m$ and then set equal to the single-output value. The EoT penalty is mean − $\gamma_{\text{amb}}$·Var in P1 and mean − $\kappa_{\text{amb}}$·SD in P2 and P3, though P2 says it follows P1. P2 says lengthscales are "calibrated to distance quantiles" while its verification table uses the constant for the fixed set $\{0.4, 0.8, 1.4\}$. P2 l.182 writes the SPD cone with the sphere macro. P2's figure (l.386) labels its Proposition 4 as "Prop. 6". P1 is cited under two keys (`efepicbreeder2026visual` in P2, `dennis2026visual` in P3 and P4). p-value notation differs across the papers (bare $p$, $p_{\text{two}}/p_{\text{one}}$, $p_1/p_2$; 0.0312 against 0.03125). The letters $\psi$, $\theta$, $g$, $\rho$, $p$, $\lambda$, $K$, $\tau$, $\phi$, $\Sigma$, $h$, $d$ and $M$ each carry two to five meanings without local disambiguation. The cap radius is $\rho \in (0, 0.25]$ in P3's theorems and 1.0 in P4.

Not checked by this reviewer: experimental sections and tables; the code; the cited source texts; P2 Thm. 2B(ii) was neither proved nor refuted.

## 7. Summary

| Manuscript | Referee recommendation | Deciding reason |
|---|---|---|
| `efe_picbreeder` | Major revision | Tables and figures mix three code states; the UFR headline is not supported by Table 2 (n=3, p ≥ 0.25) |
| `llm_efe_picbreeder` | Reject, resubmit after rerun | The non-EFE controls match or beat EFE on the UFR and forgetting metrics; the H2 "cure" rests on one unblinded 16-item audit |
| `ufr_adapter_grafting` | Reject, resubmit after full re-run | The adapter sits at frozen-base accuracy (lift +0.002 nats), so every forgetting ratio compares a near-null intervention with arms that moved |
| `p4_plasticity_frontier` | Major revision | Mechanism claims are not isolated by the controls; the scorecard matches neither the artifacts nor the current scorer; scorer edited post hoc |

Five points recur across reviewers and papers. First, effect-size matching: P2, P3 and P4 each report forgetting or collateral ratios between arms that adapted by very different amounts, and in P3 and under SGD in P2 the advantage disappears or reverses once that is accounted for. Second, attribution: no paper has the control that separates the method from sparsity or parameter isolation (selector-ablated NEAT in P1 and P2, a random subspace graft in P4), and where such a control exists (random mask in P3, Fixed-Goal and Direct NEAT in P2) it matches the method. Third, the "dark matter" and "awakening" quantities are at their null or definitional values. Fourth, provenance: every manuscript mixes numbers from before and after the remediation commits, and P4's scorer was changed after the results. Fifth, n = 5 with a shared dataset across seeds cannot reach two-sided 0.05, and the bootstrap intervals quoted beside the sign tests are anticonservative.

The mathematics that is correct is the linear-Gaussian observer algebra, the multinomial Fisher bound, the cap geometry, the isotropic null and the Adam step algebra. The five wrong statements are P1 Prop. 1's limit-cycle clause, P2 Prop. 1's five-modes clause, P3 Thm. 1(3)'s $d/K$ reading, and P4 Thm. 2(2) and 2(3). The open mathematical obligation is P2 Thm. 2B(ii).

The two measurements the reviewers identify as most decisive are a same-norm random-direction (or random-256-subspace) control for P4's dark-matter claim together with a measured $\cos\theta(D_8; g_t)$ against $\sqrt{K/d}$, and a same-split run of all P3 arms with a no-adapter row and forgetting reported at matched lift.

Nothing in this file has been adjudicated. Reviewer claims that rest on the code audit inherit its unadjudicated status, and the block B re-run that several P3 findings cite covers Gemma-3 only on four seeds.

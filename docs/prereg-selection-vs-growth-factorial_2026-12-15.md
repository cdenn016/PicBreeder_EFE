# Design: does open-ended selection or NEAT growth produce factored CPPN representations? (2026-12-15)

Status: design, written before any run of it. Amended on 2026-12-15 before the pilot: the matched size is fixed from the EFE winners, growth cells select size-matched winners from the whole run, and all evolved cells are re-evolved at one commit (each run takes about 2 minutes). It replaces the fixed-target factorial of 2026-12-11 (`docs/prereg-factored-representation-factorial_2026-12-11.md`), whose pilot ended "not comparable" because no cell, including gradient descent at the exact evolved topology, refit an evolved image above 30 dB. This design avoids that failure by never asking any process to reproduce a target: every cell evolves or constructs its own networks, and factoredness is measured on those networks directly.

## Question

Paper 1 reports that layerized evolved networks reuse feature maps more than gradient-trained twins and carry less hidden-unit symmetry energy. The selector table already shows that the signature is not specific to the EFE selector: RND and uniform-random selection show it too, and uniform random, which applies NEAT's mutation and crossover with no selection pressure, shows the symmetry gap at p = 0.004 (9 of 9 genomes). Two explanations remain. Under the first, open-ended selection produces factoredness and drift happens to reach it too. Under the second, NEAT's incremental structural growth (and its sparse, mixed-activation DAG prior) produces it, whatever the selection. The design separates three levels of process (no evolution, mutation without selection, mutation with selection) from two levels of growth (incremental, fixed topology), at matched network size.

## Cells

Every cell uses the Paper 1 HSV CPPN configuration at 112 by 112, ten seeds (`dev5_plus_fresh5`), and the selector-table budget (200 generations, population 48, 12 parents, winners pooled over the last 10 generations).

| Cell | Process | Growth | Notes |
|---|---|---|---|
| G-EFE | EFE RFF-BLR selection | incremental NEAT | re-evolved at the run's commit |
| G-FG | fixed-goal CLIP selection | incremental NEAT | `FixedGoalClipObserver`; one concept per seed, drawn before the run from the Paper 1 concept list with a fixed RNG |
| G-DRIFT | uniform random selection | incremental NEAT | re-evolved at the run's commit |
| F-EFE | EFE RFF-BLR selection | fixed topology | `add_node_rate = 0`, `add_conn_rate = 0`, `toggle_conn_rate = 0`; weights, biases and activations still mutate |
| F-FG | fixed-goal CLIP selection | fixed topology | as F-EFE |
| F-DRIFT | uniform random selection | fixed topology | as F-EFE |
| R-CONSTRUCT | none (random construction) | none | random sparse DAGs drawn directly at the matched size, weights from NEAT's initializer |

Fixed-topology cells start every genome at the matched size of N = 23 hidden nodes and E = 74 enabled connections, the medians of the ten EFE RFF-BLR genomes audited for the selector table, fixed before any factorial run. A pooled median over EFE and drift winners was not used: in the stored runs the EFE winners have 19 to 27 hidden nodes, while uniform-random drift reaches 57 by generation 200, so a pooled median (42) matches neither. The same observation means the selector table's drift genomes were not size matched to the EFE genomes. The starting DAG is drawn by the R-CONSTRUCT generator, so F cells and R-CONSTRUCT share a structural prior and differ only in whether the weights then evolve.

## Measurements

Primary metrics, computed on each cell's audited networks with the existing Paper 1 code (the selector audit with twins switched off):

1. novel-map fraction over live hidden units (|rho| at most 0.98 to every earlier map, live units only, the D2-corrected definition);
2. PCA symmetry energy over active hidden units (`pca_active_hidden_sym_energy`, pooled RGB, the D5-corrected definition).

Secondary: raw novel-map count, raw hidden symmetry energy, column-sweep symmetry preservation, and the masked fine-tuning forgetting probe. SGD twins are not part of the primary analysis. Twins of the R-CONSTRUCT networks may be added as a secondary check, because random networks are easier targets for gradient descent than evolved ones.

Size matching. Growth cells record the winners of every generation, and the audited genomes are the distinct winners whose hidden-node count is closest to N (ties by selector score), with their generations reported. This is the primary selection; it gives up budget matching for size matching, because drift passes N long before the last generation. The winners of the last 10 generations, size matched within that window, are recorded as the secondary, budget-matched selection. Fixed-topology cells and R-CONSTRUCT are at N by construction. Because the fit gap in the existing twins tracks network size (rho = -0.90), size is also entered as a covariate in a secondary per-genome regression of each primary metric on cell indicators and hidden-node count.

Audit size. Five size-matched genomes per cell and seed, which gives 50 networks per cell. The seed is the unit of analysis: per-seed means are compared.

## Hypotheses and predictions

S1 (selection produces factoredness). With growth held incremental, G-EFE is more factored than G-DRIFT on both primary metrics (lower novel-map fraction, lower symmetry energy). If open-ended selection is the cause, S1 holds.

S2 (growth produces factoredness). Within each process level, the incremental cell is more factored than its fixed-topology counterpart (G-EFE against F-EFE, G-DRIFT against F-DRIFT, G-FG against F-FG) on both primary metrics. If NEAT growth is the cause, S2 holds while S1 fails.

S3 (the structural prior suffices). F-DRIFT and R-CONSTRUCT are equivalent within the margins. If they are, a random sparse mixed-activation DAG at this size already has the measured signature, and weight evolution without selection adds nothing.

S4 (the objective type does not matter). G-EFE and G-FG are equivalent within the margins. This restates H3 of the 2026-12-11 design in a form that needs no target refit.

S1 and S2 can both hold. The attribution reported in Paper 1 follows from which of them holds.

## Analysis

All comparisons are paired by seed, with the exact two-sided sign-flip p-value (smallest attainable p at n = 10 is 0.002) and the paired-t 95% interval. Superiority hypotheses (S1, S2) need Holm-adjusted p at most 0.05 on both primary metrics, with Holm applied over the four comparisons of S1 and S2 on each metric. Equivalence hypotheses (S3, S4) use the margins of the 2026-12-11 design, fixed again here: 0.10 in novel-map fraction and 10% of the reference cell's mean in symmetry energy. A hypothesis holds when the 90% paired-t interval lies within both margins.

Main effects of process and growth come from within-growth and within-process contrasts. An interaction is reported but not interpreted at n = 10.

## Decisions fixed now

If S1 holds, Paper 1 may attribute the UFR signature to open-ended selection, limited to selectors that pass S1 against drift. If S2 holds and S1 fails, Paper 1 attributes the signature to NEAT's incremental growth and says that the selector does not produce it. If S3 holds, the paper says the signature is already present in random sparse DAGs of this size and drops any claim that evolution produces it. If neither S1 nor S2 holds and S3 fails, the attribution is reported as unresolved at n = 10.

Not in scope: changes to recorded analyses, human ratings, GPU runs.

## Implementation needed before the pilot

1. A fixed-topology NEAT mode: set the three structural mutation rates to zero and seed the population with R-CONSTRUCT genomes at (N, E). Check that crossover cannot change topology when every parent shares one topology; if it can, fix crossover to the shared topology in this mode.
2. An R-CONSTRUCT generator: a random DAG with N hidden nodes and E enabled connections over the 4 inputs and 3 outputs, every hidden node on some input-to-output path, activations drawn from the Paper 1 activation set, weights and biases from NEAT's initializer.
3. A Paper 1 fixed-goal arm, `SelectorArm("fixed_goal_clip", ...)`, using `FixedGoalClipObserver` with a per-seed concept fixed in the config before the run.
4. A twin-free audit path in `run_selector_ablated_ufr.py` (`--num-twins 0`), with the primary metrics computed on the evolved network alone.
5. Unit tests for each: topology invariance under the fixed mode, path coverage and size in the generator, concept fixing in the fixed-goal arm.

## Pilot and cost

Pilot: one seed, all seven cells, five genomes per cell, to check run time, that fixed-topology cells keep their topology, and that R-CONSTRUCT networks render non-constant images. The pilot computes no comparison.

Evolution in the selector-table runs took 1.3 to 3.6 minutes per run on 8 threads. The registered run needs 40 new evolution runs (four new cells, ten seeds) plus 10 R-CONSTRUCT draws and the twin-free audits of 350 networks. The estimate is 2 to 4 hours on 8 threads, to be replaced by the pilot's measured time.

## Pilot 1 outcome and Amendment 2 (2026-12-15, before any registered run)

Recorded from `pilot.json`; no comparison was computed and the per-cell metrics were not used for any decision. Seed 42, all seven cells, five genomes each, 4 threads: 17.1 minutes in total, 1.2 to 3.7 minutes of evolution and 0.3 to 0.6 minutes of audit per cell. The fixed-topology cells kept their topology in every winner, and every audited render was non-constant.

Two defects of the design were found. First, the fixed-topology cells audited generation-0 genomes: every genome in those cells ties on size, and the tie was broken by selector score, which is highest early under EFE (the posterior has not contracted) and carries no information under drift. Size ties are now broken by the latest generation. Second, fixed-goal growth (G-FG) never reached the matched size: its winners peaked at 9 hidden nodes and ended at 7, against N = 23, so G-FG cannot be size matched to the other growth cells. G-DRIFT reached N at generation 55, as expected from the stored runs.

Amendment 2 adds a cell, R-MATCHED: for every audited genome of a growth cell, one random sparse DAG with that genome's exact hidden-node and enabled-connection counts (raised to the path-coverage minimum where needed, which is reported). Each growth cell is compared with its own R-MATCHED genomes (paired by seed) as a size-specific null, in addition to the comparisons of the design. G-FG enters S2 and S4 only through these size-specific contrasts and through the size-covariate regression; its raw comparison with G-EFE is reported as not size matched.

## Registered run outcome (2026-12-16)

Ten seeds, all eight cells, five genomes per cell and seed, 8 threads, 124 minutes. The analysis is `scripts/analyze_selection_growth_factorial.py` (written after the run, implementing the Analysis section above and Amendment 2 without change), output `analysis.json`. Two genomes failed the float32 conditioning bar of the selector table and were excluded.

No registered hypothesis holds. S1 fails: G-EFE is not more factored than G-DRIFT (novel-map fraction 7/10 lower, Holm p = 0.70; symmetry energy 4/10, Holm p = 1.0). S2 fails for every contrast; the largest effects are in symmetry energy, G-DRIFT below F-DRIFT (7/10, Holm p = 0.38) and G-EFE below F-EFE (8/10, Holm p = 0.40). S3 fails, and not for lack of power: the 90% interval of F-DRIFT minus R-CONSTRUCT lies entirely above zero on both metrics (novel-map fraction +0.077, [+0.020, +0.135]; symmetry energy +0.456, [+0.108, +0.805]), so weight evolution without selection makes a random sparse DAG less factored, not equivalent to it. S4 fails on symmetry energy (interval [-0.21, +0.65] against a margin of 0.12) and is not size matched (G-FG has 9.4 hidden nodes).

Against their size-matched random DAGs (Amendment 2), no growth cell differs on either primary metric after Holm (smallest adjusted p 0.22). On the secondary, structural-unit novel-map fraction, G-EFE is below its random DAGs on 8/10 seeds (p = 0.023, Holm 0.070).

Under the decision rule fixed above, the attribution is unresolved at n = 10. Descriptively, random construction at the matched size (R-CONSTRUCT) has the lowest symmetry energy of all cells at that size (only the 9-node random DAGs matched to G-FG are lower) and a novel-map fraction level with G-EFE, so the levels of both primary metrics measured on evolved genomes are already reached by random sparse mixed-activation DAGs of the same size.

Correction (2026-12-24). The sentence on S3 above says too much. The 90% interval lies above zero on both metrics, but on both it also overlaps the region of equivalence: [+0.020, +0.135] against a margin of 0.10 in novel-map fraction, and [+0.108, +0.805] against a margin of 0.108 in symmetry energy. The test therefore shows neither that the two cells are equivalent nor that they differ by more than the margin. S3 is not affirmed, and it is undecided. What the runs show is a difference above zero (exact sign-flip p = 0.041 and 0.047, not corrected for the two metrics). The decision rule is not affected, since it only asks whether S3 holds.

## Secondary check: twins of R-CONSTRUCT (2026-12-16)

Run after the registered analysis, as the secondary check listed under Measurements. One R-CONSTRUCT network per seed was regenerated from the factorial's RNG streams (verified against the stored audits on seeds 42 and 6067 and, inside the run, on every seed) and audited with three dense twins under the selector-table protocol (`scripts/run_rconstruct_twins.py`, 16 threads, 125 minutes). Four of ten networks have all three twins at parity; three stall between 20 and 32 dB, so random networks are not easier targets than evolved ones.

Against their own twins the random networks have a lower novel-map fraction on all four admissible networks (0.576 against 0.904, p = 0.125, the floor at n = 4) and lower PCA symmetry energy on all ten seeds (0.94 against 1.67, p = 0.002). Paired by seed with the RFF-BLR genomes of the retrained selector table, the novel-map gap to the twins is the same size (-0.30 against -0.29 on the three seeds admissible in both, p = 1.0), and the symmetry gap is larger for the random networks (-0.73 against -0.12, 8/10, p = 0.014). The random networks are held at 23 hidden nodes, the RFF-BLR genomes range from 19 to 27.

### Five networks per seed (2026-12-17)

The same check extended to all five R-CONSTRUCT networks per seed (`--genomes-per-seed 5`, 16 threads, 478 minutes; all 50 regenerated networks matched the stored audits). 22 of 50 networks have all three twins at parity, and every seed keeps at least one. Against their own twins the random networks have a lower novel-map fraction on all ten seeds (0.562 against 0.931, p = 0.002), and lower symmetry energy on all ten (PCA basis 1.08 against 1.66; live units 1.11 against 1.65; both p = 0.002). Paired with the RFF-BLR genomes, the novel-map gap to the twins is larger for the random networks on the five seeds where both are admissible (-0.34 against -0.24, 3/5, p = 0.38), and the symmetry gap is larger on ten (PCA -0.58 against -0.12, 8/10, p = 0.031; live units -0.54 against -0.07, p = 0.012). Neither group forgets less than its twins after masked fine-tuning (RFF-BLR 2/5, p = 0.81; random 5/10, p = 0.40). The one-per-seed summary is kept as `summary_g1.json`.

Departure in the registered run. Every cell of the registered run of 2026-12-16 used RGB output, although the design above names the HSV configuration. The HSV run was made later.

## Amendment 3 (2026-12-23, before the HSV run and before the supplementary RGB run)

In the crossover of two parents, the genes that only one of them has come from the parent with the higher score. If the two scores are equal, the code so far gave the child these genes from both parents. Under random selection all scores are equal, so this happened in every crossover of G-DRIFT, whereas in the registered run no two parents of G-EFE and 58 of the 132,000 parent pairs of G-FG, all from one seed, had equal scores. G-DRIFT therefore differs from the other growth cells in the crossover as well as in the selection, and most of the growth of its networks comes from the crossover. In F-DRIFT all genomes share one topology, so no gene belongs to only one parent. Since random choice does not look at the pictures, the runs of G-DRIFT can be repeated without them (`scripts/replay_random_parents.py`). Under the rule of the registered run the repetition agrees with the stored sizes in every generation: the final populations have 64.0 nodes, which is the limit, and 246.4 connections. If one of the two parents, drawn at random, supplies the genes that only one of them has, the final populations have 27.4 nodes and 67.7 connections, against 30.3 and 76.0 in G-EFE. The five genomes per seed closest to 23 hidden nodes then have 21.3 hidden nodes and 69.1 connections on average and come from generation 197, against 22.9, 88.4 and generation 59 in the registered run and 22.7, 72.3 and generation 190 in G-EFE. On three of the ten seeds they average only 17 to 20 hidden nodes, so that G-DRIFT will be matched to 23 hidden nodes less closely than before.

The second rule (`drift_crossover: one_parent`) now holds for G-DRIFT in the HSV run (`configs/reruns/selection_growth_factorial_hsv.yaml`) and in a supplementary RGB run of G-DRIFT and of the random graphs matched to it (`configs/reruns/selection_growth_factorial_rgb_one_parent.yaml`). It was fixed before either run was started. F-DRIFT keeps the first rule and evolves the networks of the registered run again. With one shared topology both rules give its networks the same distribution, but they assign the random draw between the parents differently, so the second rule would only replace these networks by another sample. All registered hypotheses, metrics, margins and decision rules stay as they are. The registered RGB run of 2026-12-16 is reported as it was, with the rule it used, and the planned repetition of its audits at a lower learning rate keeps that rule, because it measures the same networks again. The supplementary run is reported beside the registered one and does not replace it. Its forgetting probe runs at the lower learning rate of that repetition, with which it is compared.

The output of the factorial now also states how many random graphs of R-MATCHED have another number of connections than their genome (Amendment 2). In the registered run this was one of 150: a graph of G-FG with 14 connections in place of 13.

## Amendment 4 (2026-12-24, before the HSV run, the repeated RGB audits and the supplementary RGB run)

The forgetting probe trains every network for 150 steps. The lower learning rate of these runs prevents most of the divergences of the registered run, but the networks still learn the edit at different speeds, so that after a fixed number of steps they have learned different shares of it. A network that learned less also changed less outside the mask, and its lower held-out error would be read as less forgetting. In a small pilot at 48 pixels, on networks of the stored runs and on stand-ins for those of the HSV run, 67 of 180 networks still kept more than half of the edit after 150 steps, and 220 of 646 pairs of networks from one seed changed their order in held-out error once both were read at the same share.

The probe therefore stores the error inside and outside the mask before training and after every step, and held-out error is read at the first step at which the error inside the mask has fallen to 0.75 of its start. This is the primary reading of the probe. The reading at 0.5 is secondary, and the one at 0.25 is descriptive. The networks that never reach a share are counted for every cell, because they are not missing at random. Each contrast is reported in two versions: the paired comparison of the seed means over the networks that reach the share, and a sign test on the seed medians in which a network that never reaches it ranks behind all others. A difference in forgetting is claimed only if both versions point in the same direction. The values after 150 steps are still reported, together with the share of the edit that is left, and so is the encoder drift of the picture in which the region inside the mask keeps its starting pixels, since the drift of the whole picture contains the edit itself.

Every audited network is stored with its audit, so that the probe can be repeated without evolving again. The probe is a secondary measurement of this design. The primary metrics, hypotheses, margins and decision rules stay as registered. The amendment was written after the pilot had been read, and there the group contrasts at equal shares had been seen: held-out error was lower under EFE than under random selection at both shares in RGB, and at 0.75 but not clearly at 0.5 in HSV. None of the three runs had been started.

Addition (2026-12-24, after the three runs of this amendment had been started). The runner now also stores the networks of the secondary, budget-matched selection, and `--genomes-from` with `--selection final_window` audits them from a finished run. The three runs were started with the version before and do not hold these networks, and no run has audited this selection so far.

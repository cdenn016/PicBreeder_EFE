# Single-weight sweeps and cyclic forgetting under the protocol of Lehman and Stanley, 2026-12-21

Hypothesis 13 of `docs/peer-review_2026-12-20.md` is not supported in either half. Scored along 24 CLIP attribute directions, the single-weight sweeps of the ten hero genomes are no more monotone, attribute-selective or semantically aligned than those of size-matched random graphs, and the same statistics do not separate the human-bred skull, butterfly and apple from random wirings of their own parts, so they do not measure the published property in the first place. Under the cyclic fine-tuning protocol of Lehman and Stanley (2026), run at 112 pixels on one rule-selected sweep per genome, the heroes' graphs forget as much as dense twins trained to draw the same picture. The twin-to-graph ratio of held-out error is 1.22 on the five heroes that pass the registered filters (graph ahead on 3 of 5, p = 0.81) and 0.90 on all seven that have a task (4 of 7, p = 0.88), and it does not differ from the ratio of matched random graphs. The manuscript's forgetting null therefore stands under the protocol it said it had not run.

Two qualifications bound that statement. Three of the ten heroes have no localized single-weight change to fine-tune toward and are absent from the test. And with seven genomes the interval on the ratio spans a factor of about five in each direction, which includes the factor of three by which the three Picbreeder graphs beat their own dense twins in the same pipeline (all nine twin runs on pixel error, eight of nine on CLIP distance). That Picbreeder result reproduces the direction of the source on its own genomes, with one genome of three at twin parity. My registered predictions for the heroes and for random graphs were both wrong: I expected a graph with 57 to 265 trainable parameters to forget less than a 29,120-parameter network whatever its origin, and over thirty cycles it does not.

## What the hypothesis asks

Section 7 of the manuscript measures proxies (novel feature maps, symmetry energy, column sweeps in DINOv2 space) of a property that Kumar et al. (2025) described by looking at pictures: sweeping one weight of a Picbreeder network changes one meaningful attribute smoothly. Lehman and Stanley (2026) later gave the property a functional test. A network is fine-tuned on a small rectangle of its image toward a sequence of targets taken from one of its own weight sweeps, out and back, for thirty cycles, and the rest of the image is watched for damage. Picbreeder networks trained this way lost little outside the rectangle, and dense networks trained by gradient descent to draw the same image lost much more. The manuscript reports that its evolved networks forget as much as their twins (5 of 10, p = 0.88) and concedes in the same paragraph that its test fine-tunes every connection of a dense layerization once toward a color shift, which is not that protocol. Hypothesis 13 says that the evolved networks pass both forms of the functional test: their single-weight sweeps are attribute-monotone where those of random graphs are not, and under the published protocol they forget less than gradient-trained twins.

Both halves need a reference point that the manuscript's own comparison lacks. The positive control of 2026-12-20 found that four of the five Section 7 proxies do not separate the human-bred skull, butterfly and apple from random wirings of their own parts, so a difference between the heroes and their twins on a proxy says nothing about the property. The same check is built into this experiment for the two new measurements: each is applied to the three Picbreeder genomes and to wiring-randomized copies of them before it is read on the evolved genomes.

## Genomes

Four groups were measured. The Picbreeder group is the three genomes released with Kumar et al. (2025), imported as in `docs/picbreeder-positive-control_2026-12-20.md`. The rewired group is 30 draws per Picbreeder genome from `matched_marginal_random_genome`, which keeps the genome's hidden activations, its multiset of connection weights, its zero biases and its size and randomizes the wiring. The evolved group is the ten hero genomes of the manuscript's twin table, one per seed, loaded by the function that the table's script uses. The random group is five draws per hero from `random_sparse_dag`, the generator of the selection-versus-growth factorial, at the hero's hidden-node and connection counts and with the hero's activation set and color mode. A random draw whose image has a pixel variance below 0.001 was discarded and redrawn. All images are 112 pixels on a side.

## Part A: sweeps scored along attribute directions

For every enabled connection $c$ of a genome and both signs, the weight was moved from $w_c$ to $w_c \pm 1$ in six equal steps, the range of the "mouth #2" task of the source. Up to 32 connections per genome, drawn with a seed fixed by the genome's name, had all their frames embedded with CLIP ViT-B/32 in float32, the model the source uses for its semantic distance. A sweep counts as visible when its last frame differs from the origin by a pixel mean squared error of at least 0.001.

An attribute is a pair of phrases, such as "a picture of a large object" and "a picture of a small object", and its direction $d_a$ is the normalized difference of the two text embeddings. There are 24 pairs (`ATTRIBUTE_PAIRS` in `src/efe_picbreeder/diagnostics/attribute_sweeps.py`), covering size, proportion, line weight, color, texture, symmetry, count, position and four face attributes. With $e_0, \dots, e_6$ the unit image embeddings of a sweep, the standardized displacement along attribute $a$ is
$$ u_{a,j} = \frac{\langle e_j - e_0, d_a \rangle}{\sigma_a}, $$
where $\sigma_a$ is the standard deviation of $\langle e, d_a \rangle$ over the unmodified images of all genomes in the experiment. Let $a^\star$ be the attribute with the largest $|u_{a,6}|$. Five statistics were registered, each averaged over the visible sweeps of a genome. The monotone fraction is the share of the six increments of $u_{a^\star,j}$ that have the sign of the total change. Selectivity is $u_{a^\star,6}^2 / \sum_a u_{a,6}^2$, the share of the attribute change carried by the leading attribute. The semantic share is the fraction of $\lVert e_6 - e_0 \rVert^2$ that lies in the span of the 24 directions. Identity is the cosine $\langle e_6, e_0 \rangle$. Straightness is $\lVert e_6 - e_0 \rVert$ divided by the length of the path through the seven embeddings. A sweep of the kind Kumar et al. describe scores high on all five: it moves steadily along one nameable direction, stays near the original picture and does not wander. The leading attribute is chosen from the frames it is then scored on, which biases the monotone fraction upward by the same amount in every group.

The correspondence between these numbers and "one meaningful attribute" is an operationalization of mine. The attribute list was written before any embedding was computed and was not revised.

## Part B: the cyclic fine-tuning protocol

The settings follow Appendix C of the source. The table lists them beside what was run.

| Setting | Lehman and Stanley (2026) | This experiment |
|---|---|---|
| Targets | six gradations of a single-weight sweep, chosen by eye | six gradations of $w_c \pm 1$, chosen by rule (below) |
| Cycle | six targets out, six back; 30 cycles, 360 target steps | the same |
| Training region | a hand-drawn rectangle around the change | the rectangle of the 2.5% to 97.5% mass quantiles of the change, padded by one pixel |
| Optimizer | Adam, learning rate $10^{-4}$, 25-iteration linear warm-up, state carried across targets | the same |
| Iterations per target | at most 300, stopping when the loss in the rectangle falls below 0.003 | the same |
| Gradient | flattened gradient scaled to unit norm before each update | the same |
| Evolved-network treatment | layerized network, gradient masked to its nonzero entries | the genome's own graph, gradient masked to its nonzero weights and biases |
| Gradient-trained treatment | bias-free GELU network, eight hidden layers of width 64 (29,120 parameters), trained from scratch on the origin image for 10,000 iterations at $3 \times 10^{-3}$ | the same |
| Forgetting | held-out MSE against the origin image, averaged over cycles; CLIP ViT-B/32 cosine distance with the origin's pixels pasted into the rectangle | the same |
| Image size | 256 pixels | 112 pixels |
| Runs | 20 seeds per treatment and task | one twin per hero and per random graph, three twins per Picbreeder genome |

Three differences deserve a sentence each. The image size is the one at which every twin and parity statistic of the manuscript was computed, and it keeps the dense twins affordable on a CPU. The source masks the gradient of a layerized network to its nonzero entries, which for the skull are 147 of 5,478 parameters; the imported skull has 59 connections, 57 of them nonzero, so the source's count includes the identity connections that layerization adds to carry a value across layers, and those are trainable there. Here the graph is trained directly, so only the genome's own parameters move, which is the stricter reading of "only connections present in the original CPPN are trained". The held-out error is averaged over pixels and the three color channels; the source normalizes by the number of pixels, and a constant factor does not affect any ratio reported below.

The task of a genome is selected by rule from its own sweeps. For each connection and sign, the per-pixel change between the origin and the last frame defines a rectangle, the central interval of the row and column marginals of the change that leaves 2.5% of the mass on each side. A sweep is admissible when its rectangle covers at most a quarter of the image, the mean squared change inside it is at least 0.02 (about seven times the early-stopping threshold, so the targets cannot be met without moving), and the mean squared change outside it is at most 0.002. The admissible sweep with the largest change inside its rectangle becomes the task. A genome with no admissible sweep is offered a second tier that allows the rectangle to cover half the image, and is excluded if that fails as well. For the rewired and random groups the graphs are taken in draw order, first-tier graphs before second-tier ones: three per Picbreeder genome and one per hero.

## Statistics and registration

The family was written to `outputs/paper1/cyclic_forgetting/registered_family.json` at 08:59 on 2026-12-21, before the sweep stage and before any thirty-cycle run. In Part A, each hero's value is compared with the mean of its five random graphs by the exact two-sided sign-flip test over the ten heroes, with a Holm correction over the five statistics. Each Picbreeder genome is placed in the distribution of its 30 rewired graphs (two-sided Monte Carlo p with the genome counted among the draws, floor 2/31), the three p-values are combined by Fisher's method, and Holm is applied over the five statistics; the smallest attainable corrected p is 0.06. In Part B, forgetting $F$ is the held-out error averaged over the thirty cycles, and tests are on $\log_{10} F$. Test B1 compares each hero's graph with its dense twin, B2 does the same for the matched random graphs, and B3 compares the twin-to-graph log ratio of each hero with that of its random graph. Each is run on the pixel error and on the CLIP distance, and Holm runs over the six. A genome enters when it has a task, its twin is at parity by the manuscript's rule ($R^2 \ge 0.99$ and PSNR of at least 38 dB on the origin image) and both treatments reach the early-stopping threshold on at least 90% of the 360 targets; the source reports 99.5% or more for its own runs. The same tests without the parity and threshold filters are reported beside them. The Picbreeder and rewired groups are too small for a test and are reported per genome.

I recorded predictions with the family: no Part A statistic would separate the heroes from their random graphs or the Picbreeder genomes from their rewirings in the direction of the property; the evolved graphs would forget less than their twins (B1); so would the random graphs (B2); the two advantages would not differ (B3); and the Picbreeder graphs and their rewirings would both forget less than every twin. Before registering I had seen the sweep screening and a two-cycle timing run on hero 42 and the skull, a one-cycle smoke test with 150-step twins on hero 42, the skull and one random graph of each, the Part A statistics of those six genomes on six connections each, and the fit of one full-budget twin on the skull (34.6 dB) and on hero 42 (50 dB).

## Part A results

The sweep stage covered 153 genomes (3 Picbreeder, 90 rewired, 10 evolved, 50 random) in 23.5 minutes on 8 threads; two rewired butterfly draws were discarded as constant. Each cell of the table gives the mean and standard deviation over the genomes of a group. The fifth column is the hero's value minus the mean of its five random graphs (paired-t interval, heroes with the higher value, exact p, Holm p). The last column gives the percentile of the skull, the butterfly and the apple among their own 30 rewired graphs, then the Fisher p and its Holm correction.

| Statistic | Picbreeder | Rewired | Evolved | Random | Evolved minus random | Picbreeder among rewired |
|---|---|---|---|---|---|---|
| Monotone fraction | 0.839 ± 0.034 | 0.801 ± 0.038 | 0.849 ± 0.062 | 0.818 ± 0.047 | +0.031 [−0.021, +0.083], 7/10, 0.21, 0.42 | 73rd, 83rd, 90th; 0.46, 1 |
| Selectivity | 0.239 ± 0.009 | 0.236 ± 0.019 | 0.236 ± 0.024 | 0.236 ± 0.019 | −0.000 [−0.022, +0.022], 5/10, 0.99, 0.99 | 27th, 63rd, 90th; 0.64, 1 |
| Semantic share | 0.049 ± 0.005 | 0.057 ± 0.007 | 0.049 ± 0.010 | 0.056 ± 0.007 | −0.007 [−0.015, +0.002], 4/10, 0.12, 0.35 | 10th, 20th, 7th; 0.27, 1 |
| Identity | 0.962 ± 0.028 | 0.976 ± 0.014 | 0.968 ± 0.016 | 0.978 ± 0.011 | −0.009 [−0.020, +0.001], 3/10, 0.084, 0.34 | 3rd, 17th, 43rd; 0.40, 1 |
| Straightness | 0.514 ± 0.090 | 0.435 ± 0.064 | 0.578 ± 0.110 | 0.473 ± 0.087 | +0.105 [+0.018, +0.191], 8/10, 0.031, 0.16 | 100th, 40th, 100th; 0.079, 0.40 |

No statistic separates the evolved genomes from random graphs after correction, and none separates the Picbreeder genomes from random wirings of their own parts, which is what I predicted. Three features of the table matter more than the tests. Selectivity is 0.24 in all four groups, so the attribute a sweep moves most carries a quarter of its attribute change and the remaining 23 carry the rest; a sweep that changed one attribute would score near one. The semantic share is 0.05 to 0.06 everywhere, against 24/512 = 0.047 for a displacement in an isotropic random direction of the embedding space, so on average the sweeps of every group move through CLIP space in directions that the 24 phrases describe about as well as they describe a random direction. And the monotone fraction is 0.80 to 0.85 in every group: a one-parameter family of pictures is nearly monotone along whatever direction it happens to move, whether or not anything bred it.

Straightness is the one statistic that leans the way the hypothesis says in both contrasts. The heroes' sweeps follow straighter paths in CLIP space than those of their random graphs on 8 of 10 seeds (unadjusted p = 0.031), and the skull and the apple are straighter than all 30 of their rewirings, the butterfly sitting at the 40th percentile. Neither survives correction (Holm p = 0.16 and 0.40). The column-sweep straightness of the positive control, measured in DINOv2 space on whole columns of the layerized network, pointed the other way for the same three genomes, so the two straightness measures do not agree with each other.

Two descriptive quantities outside the registered family differ between the evolved and the random group, unadjusted. A third of the heroes' sweeps change the picture at all (0.34 against 0.62 of the random graphs' sweeps, lower on 9 of 10 heroes, p = 0.014; hero 5501 has 3% visible sweeps), which is the share of connections that do nothing visible when moved by one unit. Among the sweeps that are visible, the heroes' are more localized: the median rectangle covers 0.70 of the image against 0.89 for random graphs (smaller on 8 of 10, p = 0.012). The Picbreeder genomes show the same lean against their rewirings (0.50 against 0.69; 30th, 17th and 13th percentile; Fisher p = 0.54), and the apple has 105 sweeps that pass the first screening tier where its rewirings average 18, more than any of the 30. Localization of the effect of a weight is therefore the only sweep property measured here on which the human-bred genomes and the heroes lean the same way against their nulls, and it is not established for either.

## Part B results

The fine-tuning stage ran 62 thirty-cycle runs in 260 minutes on eight single-thread workers. Twenty-eight genomes had a task: the three Picbreeder genomes, nine rewired graphs, seven heroes and nine random graphs. At the registered sweep range of one unit, heroes 3141, 4243 and 5501 have no admissible sweep in either tier, and none of the five random graphs of hero 4243 has one. Ranges of 0.5, 2 and 3, which I screened for the three heroes without changing the rule, add only a second-tier sweep for hero 4243 at 2 and 3. The exclusions and their consequence, that the hero tests have at most seven pairs and a smallest attainable Holm-corrected p of 0.094, were written to `registered_note_before_forget.json` before the batch started. Hero 512 and the random graphs of heroes 42 and 5501 use second-tier tasks; every other task is first-tier.

The dense twins fit the four groups unequally, and the parity rule removes most of the comparison outside the evolved group.

| Group | Genomes with a task | Twin PSNR (dB) | Twins at parity | Targets reached, graph | Targets reached, twin | Pass the registered filter |
|---|---|---|---|---|---|---|
| Picbreeder | 3 | 37.5 ± 3.9 | 1 | 1.00 | 1.00 | 1 |
| Rewired | 9 | 24.5 ± 10.0 | 1 | 0.80 | 0.71 | 0 |
| Evolved | 7 | 52.6 ± 10.8 | 6 | 0.96 | 0.99 | 5 |
| Random | 9 | 40.1 ± 14.6 | 4 | 0.96 | 1.00 | 3 |

The twins of the apple reach 41.9 to 42.4 dB; those of the skull (34.7 to 36.7 dB) and of the butterfly (34.1 to 36.1 dB) fall short of 38 dB. The rewired pictures are much harder for the eight-layer network. One of nine rewired twins is at parity, and the twins of two skull rewirings collapsed during their own training to a constant picture ($R^2 < 0$) that 300 iterations per target did not move; those two are left out of every statement below. In the evolved group the twin of hero 256 is at 35.2 dB and the graph of hero 512 reached the threshold on 79% of its targets, so the registered filter keeps heroes 42, 137, 1024, 2027 and 6067.

The tests are reported as the advantage of the graph, $\log_{10}(F_{\text{twin}} / F_{\text{graph}})$, which is positive when the graph forgets less. Each cell gives the mean, the paired-t interval, the number of genomes on which the graph is ahead (for B3, on which the hero's advantage exceeds that of its random graph) and the exact two-sided p. Every Holm-corrected p is 1.

| Test | Outcome | Registered filter | All genomes with a task |
|---|---|---|---|
| B1, hero graph against its twin | pixel error | +0.09 [−0.75, +0.92], 3/5, 0.81 | −0.05 [−0.75, +0.66], 4/7, 0.88 |
| | CLIP distance | −0.07 [−0.51, +0.36], 2/5, 0.63 | +0.00 [−0.34, +0.34], 3/7, 1.00 |
| B2, random graph against its twin | pixel error | −0.41 [−1.61, +0.79], 0/3, 0.25 | −0.06 [−0.50, +0.37], 3/9, 0.70 |
| | CLIP distance | +0.09 [−0.65, +0.83], 2/3, 0.75 | +0.11 [−0.24, +0.46], 6/9, 0.49 |
| B3, hero advantage minus random advantage | pixel error | one pair (hero 42), not computed | −0.13 [−1.17, +0.91], 4/7, 0.77 |
| | CLIP distance | one pair, not computed | −0.10 [−0.77, +0.56], 2/7, 0.70 |

The first pass of the analysis script restricted B2 to the random graphs of heroes that themselves had a task. The registration says the heroes' matched random graphs, so the script was corrected to all nine before any number entered this note; the restricted version gave +0.08 on 7 graphs (3 of 7, p = 0.78) and no registered test.

The per-genome values behind B1 to B3 follow, with $F$ the held-out pixel error averaged over the thirty cycles.

| Hero | Graph $F$ | Twin $F$ | Twin PSNR | Advantage | Random graph $F$ | Its twin $F$ | Twin PSNR | Advantage |
|---|---|---|---|---|---|---|---|---|
| 42 | 0.0084 | 0.0012 | 54.9 | −0.85 | 0.00043 | 0.00037 | 59.0 | −0.06 |
| 137 | 0.0036 | 0.0020 | 43.7 | −0.25 | 0.0018 | 0.012 | 49.7 | +0.82 |
| 256 | 0.0013 | 0.0036 | 35.2 | +0.44 | 0.029 | 0.0049 | 24.1 | −0.77 |
| 512 | 0.0058 | 0.00036 | 60.2 | −1.21 | 0.0013 | 0.0052 | 32.1 | +0.59 |
| 1024 | 0.00005 | 0.00015 | 62.9 | +0.44 | 0.15 | 0.11 | 27.5 | −0.14 |
| 2027 | 0.0031 | 0.0046 | 63.7 | +0.18 | 0.0090 | 0.013 | 28.4 | +0.16 |
| 6067 | 0.0011 | 0.0090 | 47.4 | +0.92 | 0.029 | 0.029 | 31.3 | −0.01 |
| 3141 | no task | | | | 0.0040 | 0.00044 | 63.0 | −0.96 |
| 5501 | no task | | | | 0.031 | 0.020 | 46.1 | −0.20 |
| 4243 | no task | | | | no task | | | |

No test is near its threshold, and the point estimates sit at zero. In geometric mean the heroes' graphs forget 1.12 times as much as their twins over the seven and 0.82 times as much over the five that pass the filter, and the random graphs forget 1.16 times as much as theirs. What the heroes show is spread. The advantage runs from −1.21 for hero 512, whose twin forgets sixteen times less than its graph, to +0.92 for hero 6067, whose graph forgets eight times less than its twin, with a standard deviation of 0.76 in $\log_{10}$ units, and the random graphs spread nearly as widely (0.57). The spread across twin seeds, measured on the Picbreeder genomes, is far smaller (0.02 to 0.12 over three twins), so the scatter between genomes is unlikely to be twin noise, although each hero has a single twin and its own seed spread was not measured. Seven genomes with this scatter bound the mean poorly: the B1 interval admits a graph advantage of a factor of 4.5 and a disadvantage of a factor of 5.7.

I had predicted that the graph would forget less than its twin in both groups, on the reasoning that a model with 57 to 265 trainable parameters, one of which generates the target exactly, has little freedom to damage the rest of the picture. The cycle-averaged error does not bear that out. The course of the error over cycles shows where the reasoning fails, and it is reported as a description chosen after the runs were read (`part_b.post_hoc` in `analysis.json`). The graph's held-out error appears in the first cycle and then stays nearly flat: its geometric mean over the heroes is 0.0011 after cycle 1 and 0.0016 after cycle 30, and 0.0058 and 0.0086 over the random graphs. The twin's error starts lower and climbs throughout, from 0.0002 to 0.0030 for the heroes' twins and from 0.0028 to 0.011 for the random graphs' twins. By the last cycle the graph is ahead on 5 of 7 heroes (advantage +0.27 ± 0.89, p = 0.44) and on 4 of 9 random graphs (+0.10 ± 0.53, p = 0.59). A longer run might therefore separate the treatments (the source reports 120 cycles for two of its variants), and on these curves it would do so for random graphs as well as for heroes. Reaching each target also costs the graph more optimization, a median of 3.6 times the twin's iterations (range 1.6 to 7.9).

The three Picbreeder genomes behave differently from both groups.

| Genome | Task: connection, sign, rectangle | Graph $F$ | Twin $F$, three seeds | Ratio | Graph CLIP distance | Twin CLIP distance, three seeds |
|---|---|---|---|---|---|---|
| Skull | 23, +, 0.24 of the image | 0.0041 | 0.0091, 0.0094, 0.0100 | 2.3 | 0.0030 | 0.0088, 0.0120, 0.0157 |
| Butterfly | 68, +, 0.25 | 0.0047 | 0.0104, 0.0172, 0.0108 | 2.7 | 0.0059 | 0.0074, 0.0101, 0.0117 |
| Apple | 102, −, 0.07 | 0.0085 | 0.0542, 0.0357, 0.0371 | 5.0 | 0.0330 | 0.0643, 0.0266, 0.0439 |

Each Picbreeder graph forgets less than every one of its three twins on pixel error, by factors of 2.3, 2.7 and 5.0, and less than eight of the nine twins on CLIP distance. That is the direction the source reports, obtained on the same three genomes with tasks picked by a geometric rule where the source chose its sweeps by eye, and it is the part of my prediction for this group that held. The gap does not come from the twins' fit. The skull and butterfly twins start with a held-out error of 0.0001 to 0.0003, at least thirty times below what they go on to lose, and the advantages computed on the increase over the starting value are +0.35, +0.43 and +0.70 against +0.36, +0.43 and +0.70 on the raw error. The gap also widens with cycles, from none after the first (geometric means of 0.0026 for the graphs and 0.0022 for the twins) to a factor of 3.7 after the thirtieth (0.0090 and 0.033). Two things keep this from being a finding about Picbreeder genomes. Only the apple's twins meet the parity rule, so under the registered filter the group contributes one genome. And three genomes cannot be told from the rest: the 23 other genomes with a functioning twin have advantages of +0.00 ± 0.58, 11 of them positive, and three genomes drawn at random from the 26 would average at least the Picbreeder mean of +0.50 with probability 0.074 (exact, one-sided, chosen after the fact).

The rewired graphs cannot carry the comparison I registered for them. With twins that draw the origin at 28 dB on average among the seven that trained, a twin's held-out error mixes forgetting with misfit, and none of the nine passes the filter. Descriptively the graph is ahead on 4 of those 7 (advantage +0.14 ± 0.46), so the prediction that the rewirings would beat every twin fails on its face. What the rewired graphs do give is the level of their own forgetting, which needs no twin. The butterfly's graph loses 0.0047 where its three rewirings lose 0.023, 0.066 and 0.056, and the apple's loses 0.0085 against 0.033, 0.061 and 0.38; the skull's 0.0041 sits among its rewirings' 0.0003, 0.0032 and 0.049. Dividing each by the mean squared change inside its task rectangle, the size of the change the run was asked to make, gives 0.055 for the butterfly against 0.55 to 0.80, 0.053 for the apple against 0.36 to 1.17, and 0.15 for the skull against 0.001, 0.033 and 0.53. The butterfly and the apple are each the least forgetful of four graphs built from the same parts, by a factor of four to five on the raw error and seven to ten per unit of task change, and the skull is not. Three rewirings per genome cannot give a percentile (first of four has p = 0.25 at best), the tasks differ between a genome and its rewirings, and two butterfly rewirings reached the threshold on fewer than half of their targets. This is a lead for a larger run of the graph treatment alone, which needs no twin, and nothing more.

One further description bears on how the hero result should be read. In absolute terms the heroes' runs forget little, a geometric mean of 0.0017 for the graphs and 0.0015 for the twins, against 0.0081 and 0.0070 for the random graphs and their twins. The twins carry that difference at least as much as the graphs do: the twin of a hero forgets less than the twin of its random graph on 6 of 7 seeds (difference in $\log_{10} F$ of −0.77 ± 1.06, p = 0.062), the hero's graph less than the random graph on 4 of 7 (−0.64 ± 1.59, p = 0.38). A dense network that has only copied the hero's picture inherits its low forgetting, so the level belongs to the picture and its task, which is why the tests are on the ratio within a genome.

## Consequences for the manuscript

Nothing in the manuscript was edited. Three of its statements are affected.

The forgetting paragraph of Section 7 says that its null "does not test their hypothesis", because it fine-tunes a dense layerization once toward a shift that is not taken from a sweep. That reservation can be replaced by a result. Under the cyclic protocol, with only the genome's own connections trained and the targets taken from its own weight sweep, the seven heroes that admit a task forget as much as their dense twins (4 of 7, p = 0.88; 3 of 5 at parity, p = 0.81), and matched random graphs do the same. The sentence should carry the interval, since an advantage of the size the Picbreeder genomes show lies inside it, and the count of heroes, since three had no task. The closing clause of the section, that the difference from gradient-trained twins "brings no protection against forgetting", is then supported in the form that none was detected under either protocol.

If the null is reported, the Picbreeder result belongs beside it. It shows that the pipeline returns the source's direction on the source's genomes, which answers the objection that the heroes' null is a defect of the reimplementation, and it should be worded as three genomes of which one is at twin parity.

The task census is a finding about the heroes that Section 7 does not have. Two thirds of a hero's connections do nothing visible when moved by one unit (a visible fraction of 0.34 against 0.62 for size-matched random graphs and 0.78 for the Picbreeder genomes), and three of the ten heroes have no connection whose effect is confined to half of the picture and large enough to train toward. The published property concerns local, meaningful effects of single weights, and a reader of Section 7 should know that for three heroes the functional test could not be posed.

## Limits

The experiment departs from the source in ways that could matter. Images are 112 pixels on a side where the source uses 256. Each genome has one task, chosen by the geometry of the change, where the source uses four hand-chosen sweeps with a coherent semantic effect; the skull's task here is connection 23, which I did not check against the source's mouth sweep, and the source states that the advantage depends on the target being compatible with the representation, a condition a geometric rule does not verify. Each hero and each random graph has one twin and the Picbreeder genomes have three, where the source runs 20 seeds per treatment, and the twin's architecture and learning rate were taken from the source without the hyperparameter search it reports. The graph treatment trains the genome's own nonzero weights and biases, 57 to 265 parameters, where the source trains the nonzero entries of a layerized network.

The tests are weak. Seven heroes give a smallest attainable p of 0.016 and intervals a factor of five wide on each side, so the result is the absence of a detected advantage, with a point estimate at zero, and it does not exclude an advantage of the size seen in the Picbreeder genomes. The parity rule leaves one Picbreeder genome, no rewired graph and three random graphs, so the registered B2 rests on three genomes and the registered B3 could not be computed. The cycle average is the outcome of the source and of the registration; the last-cycle comparison and every statement about the course of the error, about absolute levels and about the rewired graphs were chosen after the runs were read.

Part A rests on an operationalization of "one meaningful attribute" by 24 text directions in CLIP space. Its null has a second reading besides the absence of the property, namely that CLIP text directions are a poor instrument for it, and the failure of the Picbreeder genomes to separate from their rewirings does not distinguish the two.

## Files and reproduction

The fine-tuning protocol, the depth-blocked graph model and the dense twin are in `src/efe_picbreeder/diagnostics/cyclic_forgetting.py`, the attribute scoring in `src/efe_picbreeder/diagnostics/attribute_sweeps.py`, and their tests in `tests/test_cyclic_forgetting.py` (14 tests, which include a float64 finite-difference check of the graph model's gradient and a comparison of its forward pass with the renderer). The runner is `scripts/run_cyclic_forgetting.py` and the analysis `scripts/analyze_cyclic_forgetting.py`. Outputs are under `outputs/paper1/cyclic_forgetting/`: `registered_family.json`, `registered_note_before_forget.json`, the per-genome units, `sweeps_index.json`, `forget_index.json` and `analysis.json`.

```
python scripts/analyze_cyclic_forgetting.py --register
python scripts/run_cyclic_forgetting.py --stage sweeps --num-threads 8
python scripts/run_cyclic_forgetting.py --stage forget --workers 8 --allow-zero-weight-tasks
python scripts/analyze_cyclic_forgetting.py
```

The option `--allow-zero-weight-tasks` was added after the run and gives its rule for the tasks. Without it the script takes no link of weight zero as a task and asks for another folder. One of the tasks above moves such a link, that of the rewiring `butterfly_r001`, which its graph cannot learn, because fine-tuning keeps zero weights frozen. `configs/reruns/cyclic_forgetting_live_tasks.yaml` repeats this rewiring alone with another task, and `python scripts/analyze_cyclic_forgetting.py --replace-units outputs/paper1/cyclic_forgetting_live_tasks` then gives all tables with the two new units in place of the stored ones and writes them to that folder.

The sweep stage took 23.5 minutes on 8 threads and the fine-tuning stage 4.3 hours on eight single-thread workers of a CPU that was shared with another job throughout.

## References

Kumar, A., Clune, J., Lehman, J., and Stanley, K. O. (2025). Questioning representational optimism in deep learning: the fractured entangled representation hypothesis. arXiv:2505.11581.

Lehman, J., and Stanley, K. O. (2026). Unified factored representations resist catastrophic forgetting. arXiv:2611.11020.

Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. ICML.

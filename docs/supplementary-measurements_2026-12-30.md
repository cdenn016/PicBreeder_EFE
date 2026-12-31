# Readings made for the review of 30 December 2026

A referee-style report of 30 December asked for readings that the stored results could give without training. Everything here was read on 30 December, after the outcomes of the runs concerned were known, and none of it is a test of a claim.

## Equal gain on the second split seed alone (finding A4)

At split seed 42 the unconfined edit and the span start from different read matrices, and at seed 137 from the same one. `llm_efe_picbreeder/scripts/reread_p4_equal_gain_seed137.py` reads the stored units of seed 137 alone. Each ratio is the change of the unconfined edit over that of the span at equal gain, with its 95% interval over the task groups that enter, and in brackets the same at the whole common gain with nothing interpolated.

The span of activation atoms (experiment 3) gives 0.34 [0.21, 0.54] over 15 groups (0.31 [0.20, 0.47]). The span of gradient atoms (E1) gives 0.94 [0.63, 1.40] (0.60 [0.39, 0.92]). With the preservation loss on both edits (E3) the ratio is 0.97 [0.66, 1.41] (0.68 [0.47, 0.98]). The spans of 16, 256 and 1024 atoms (E8) give 0.56 [0.30, 1.02], 1.35 [1.03, 1.79] and 0.94 [0.67, 1.32] (0.38 [0.24, 0.59], 0.87 [0.62, 1.23] and 0.66 [0.42, 1.02]). Each of the six upper limits lies below two, as on both seeds together.

## The gradient directions at matched test gain (finding A6)

The values 4.64 [2.65, 8.15], 7.65 [2.89, 20.27] and 3.05 [1.70, 5.46] in the addendum to `docs/reading-rules_2026-12-30_e7.md` were read with the logarithm of the change linear in the gain, the rule that the editing paper rejects. `llm_efe_picbreeder/scripts/diagnose_p4_gradient_span_check3.py` now reads them with the change a power of the gain, as the primary reading does, and prints both. With the power rule the ratio of the gradient span over the SAE span at equal test lift is 2.06 [1.50, 2.84] over 18 task groups, 3.39 [1.99, 5.77] on Gemma-3-1B and 1.31 [0.87, 1.99] on Gemma-2-2B.

## The composite's own spread (finding B1)

The composite is the mean of four differences, each in units of the pooled standard deviation of one proxy between the rewirings of a network. The pooled standard deviation of the composite itself within rewirings is 0.612 in `outputs/paper1/human_bred_control/REPORT.md` and 0.606 in `outputs/paper1/m8_random_selection/REPORT.md`. The lead of 0.251 of the human-bred networks is 0.41 of the former.

## Concept networks against rewirings without relays (finding B3)

`outputs/paper1/m3_one_count_rule` already holds the count. At the threshold of 0.001 the evolved concept networks have a smaller share of distinct maps than their rewirings on their own live units, 0.775 against 0.830 (difference -0.052 [-0.073, -0.032], 100 seeds). With relays left out on both sides the order turns, 0.897 against 0.863 (0.035 [0.013, 0.056]).

## The forgetting of the bred networks (finding B4)

From the stored runs of `outputs/paper1/cyclic_forgetting_human_bred`. The 45 networks that enter the primary outcome reached 56.4% of their targets and their 90 rewirings 68.5%; the report's 62% and 71% are over all 60 bred and 103 rewired runs. The bred networks took 176.5 optimization steps per target and the rewirings 166.3. Of the 90 rewiring tasks, 20 are of the second tier. On the 28 networks whose rewirings both have a first-tier task, the bred networks forget 1.48 [0.80, 2.74] times as much.

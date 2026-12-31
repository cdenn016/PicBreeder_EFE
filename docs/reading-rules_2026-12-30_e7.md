# Experiment E7, a span of gradient directions at equal gain: how the run is read (written 30 December 2026, before it was run)

The author approved the run on 30 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Purpose.** E6 found that a span of 64 SAE atoms chosen by the gradient of the task loss (`span64_attr`) changes untouched skills less at equal gain than a span of principal components and than a random span. Part of that may be owed to the choice by the gradient and not to the dictionary. E7 takes the directions from the gradient itself, with no dictionary.

**What is run.** One new arm, `span64_grad`, with seeds 42 and 137 and the 22 tasks per model. With $G \in \mathbb{R}^{n \times d}$ the gradients of the task's training loss at the unedited model on the $n$ content tokens of its training prompts, the gradient that `span64_attr` uses, its 64 directions are the leading right singular vectors of $G$, without centering,

$$P^{*} = \arg\max_{P} \sum_{t=1}^{n} \lVert P g_t \rVert^{2} \quad \text{over orthogonal projections } P \text{ of rank } 64 .$$

No background statistic enters, unlike in the atom score, which divides by one plus the spread of the latent on off-topic text. The router, the read matrix, the minibatches, the optimizer, the rates and the snapshots are those of experiment 3, and `span64_attr` is the stored arm of E1. Twelve stored units per model (`span64_attr` of E1 and `free_r4` of experiment 3, Suite C1, seed 42) are computed again first, into a folder of their own that E8 uses as well. The commands, run one at a time from the repository root, are

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_gemma3_1b.yaml --arms free_r4 span64_attr --seeds 42 --suites c1 --num-threads 6 --output-root llm_efe_picbreeder/outputs/paper4/p4_equal_gain_followups_check/gemma3_1b
    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_gradient_span_gemma3_1b.yaml --num-threads 6

then both with `gemma2_2b` in place of `gemma3_1b`, and then `llm_efe_picbreeder/scripts/analyze_p4_equal_gain_followups.py e7`. The expected time is about 1.5 hours.

**Known when this was written.** All results of experiment 3 and of E1 to E4 and E6. In E1 the unconfined edit changes 0.86 [0.66, 1.13] times as much as `span64_attr` at equal gain. In E6 the principal-component span and the random span change 5.7 [4.3, 7.6] and 5.8 [4.4, 7.8] times as much as `span64_attr`. The new arm has been run on tiny random models in the tests only. No span of gradient directions has been trained on either language model.

**What is expected.** The first gradient step of the unconfined edit writes combinations of the rows of $G$, so that the span of their leading directions may behave much as the unconfined edit does, which would put the ratio near one. This is a guess and decides nothing.

**Checks, read first.** (0) All new, stored and recomputed units are present. (1) The recomputed units return the stored lifts and KL values at every snapshot, to a relative difference of 1e-6. (2) The new arm starts from the same read matrix as `span64_attr` on every task and seed. (3) The test lift of the new arm at its matched readings agrees with that of `span64_attr` within 0.1 nats. (4) At least 14 of the 18 task groups enter the ratio, a task entering if both arms gain 0.1 nats. If check 0, 1, 2 or 3 fails, the outcome is printed and not read until the cause is found. If check 4 fails, the outcome is undecided, and the best gains of the arms are reported. The number of units whose gradient has rank below 64, so that the span is smaller, is printed.

**Tests.** The units are the 18 task groups of experiment 3, each the mean over the tasks, models and seeds that enter it. 95% t interval and exact two-sided sign-flip test of the mean log ratio against 0.

**Primary reading.** The change on the T0 prompts of `span64_grad` divided by that of `span64_attr`, at 25, 50, 75 and 100% of the lower of their two best lifts, the change being a power of the lift between two snapshots and proportional to its square before the first, as in E1 and E6. A ratio above one means that the SAE span changes less. The cases are taken in this order:

1. The upper 95% limit lies below 1.25: the claim that the SAE span changes less by at least a factor of 1.25 is refuted.
2. The lower limit lies above 1: it is supported that the SAE span changes less.
3. Otherwise it is undecided.

The verdict is written without qualification only if the reading with nothing interpolated at the whole common gain gives the same case.

**What follows for the text.** If the claim is refuted, the editing paper says that at equal gain the SAE atoms are not measurably more local than the leading directions of the gradient, and that what set them apart from the other spans of E6 is the choice by the gradient and not shown to be the dictionary. If it is supported, it says that the atoms are more local than the gradient's own directions as well. If it is undecided, it says that the run does not tell the two apart.

**Second readings.** None changes the primary reading. The unconfined edit and the activated span over the new arm. The other readings of the primary pair, as in E1. The best and last gain of every arm, the number of task, model and seed combinations in which an arm never gains 0.1 nats, the relative norm of the edit and the change per squared norm.

## Added after the outcome, 30 December

The rule above is unchanged. Checks 0, 1, 2 and 4 passed and check 3 failed: at equal lift on the matching prompts, the test lift of the gradient span is 0.124 nats below that of the attributed span in the mean. By the rule the primary reading, a ratio of 1.92 [1.39, 2.67], is not read until the cause is found. The cause was looked for with `llm_efe_picbreeder/scripts/diagnose_p4_gradient_span_check3.py`, which was written after the outcome. The readings are interpolated to the same matching lift, so the whole gap is a gap in how much of that lift reaches the test prompts. The test lift of the attributed span lies 0.132 nats above the matching lift read, and that of the gradient span 0.008 nats above it (0.085 and -0.087 on Gemma-3-1B, 0.180 and 0.102 on Gemma-2-2B), and the difference grows from -0.039 at 25% of the common gain to -0.221 at the whole of it. The gain of the gradient span therefore carries over less well from the prompts it is matched on. Where the primary ratio is read, the gradient span has learned less on the test prompts than the attributed span, which lowers its change there and with it the ratio. The cause thus works against the claim that the SAE span changes less.

With the cause found, the primary reading falls under case 2 of the rule, supported, and so does the reading with nothing interpolated at the whole common gain, 1.55 [1.01, 2.39]. Read at equal lift on the test prompts in place of the matching prompts, which the rule did not provide for and which is only described, the ratio is 4.64 [2.65, 8.15] over 18 task groups (7.65 [2.89, 20.27] on Gemma-3-1B, 3.05 [1.70, 5.46] on Gemma-2-2B). The primary reading does not hold on each model alone: it is 4.27 [2.46, 7.39] on Gemma-3-1B and 0.86 [0.54, 1.35] on Gemma-2-2B. A statement taken from this run has to say that check 3 failed, what the cause was, and that on Gemma-2-2B the ratio at equal matching lift is not above one.

## Corrected on 30 December, after a review

The values at equal test lift above, 4.64 [2.65, 8.15], 7.65 [2.89, 20.27] on Gemma-3-1B and 3.05 [1.70, 5.46] on Gemma-2-2B, were read with the logarithm of the change linear in the gain, not with the power rule of the primary reading. With the power rule they are 2.06 [1.50, 2.84], 3.39 [1.99, 5.77] and 1.31 [0.87, 1.99] (`docs/supplementary-measurements_2026-12-30.md`). The primary reading and the argument for counting the claim as supported do not depend on them.

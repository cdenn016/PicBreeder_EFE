# Experiment E2, confined and unconfined edits at small gains: how the run is read (written 28 December 2026, before it was run)

**Purpose.** At the largest gain that both edits reach, an edit confined to 64 SAE atoms does not halve the change on untouched skills against an unconfined rank-4 edit (experiment 3 for atoms chosen by activation, E1 for atoms chosen by the gradient). At small gains the order is not known. There the unconfined edit of experiment 3 passes from no gain to a large one in one or two steps, so that its change at a small gain has to be interpolated, and the readings disagree. E2 trains the edits slowly enough that every arm passes through small gains in several snapshots, and reads them with nothing interpolated.

**What is run.** Three arms, `free_r4`, `span64` and `span64_attr`, as in experiment 3 and E1, with the rate of the edit lowered from 0.01 to 0.001, 140 steps per task in Suite C1 and 112 in Suite C2 for both models, and snapshots after steps 4, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32, 36, 42, 48, 56, 64, 72, 80, 90, 100, 112, 126 and the last step. Router, atoms, read matrices, minibatch generators and prompts are those of experiment 3 at seed 42. Only seed 42 is run, because of the time. All units are new, so no stored unit enters a ratio. From the repository root, one job at a time:

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_smallgain_gemma3_1b.yaml --num-threads 6

then the same with `gemma2_2b`, then `llm_efe_picbreeder/scripts/analyze_p4_equal_gain_smallgain.py`. The expected time is about 6 hours, from a measured 0.29 and 0.39 s per training step and 2.5 and 3.5 s per snapshot on the two models. That measurement was made with a rate of zero and shows nothing about any outcome.

**Known when this was written.** All results of experiment 3, of its second analysis and of E1. For the unconfined edit over the span chosen by the gradient, E1 gives 0.86 [0.66, 1.13] over four levels with the change interpolated as a power of the gain, and 1.21 [0.93, 1.59] at a quarter of the common gain; with nothing interpolated, 3.85 [2.91, 5.09] at a quarter and 1.23 [0.82, 1.85] at a half of it; and 2.62 [1.97, 3.49] over four levels with the span interpolated and the unconfined edit not. For the span chosen by activation the corresponding values of experiment 3 are 0.61 [0.42, 0.89] interpolated at a quarter, and 2.87 [1.86, 4.44] and 0.75 [0.45, 1.23] with nothing interpolated at a quarter and a half. No edit has been trained at a rate of 0.001 in this setting.

**The reading.** For two arms on one task and model, the common gain is the lower of their best lifts on the matching prompts, over all snapshots. At a level, a share of the common gain, each arm is read at its first snapshot whose lift reaches the level, and the log ratio of the two changes on the T0 prompts is taken. A task enters if the common gain is at least 0.1 nats. The units are the 18 task groups, each the mean over the tasks and models that enter it.

**Checks, read first.** (1) All 66 training units per model are present. (2) `span64` and `span64_attr` start from one read matrix on every task. (3) The test lifts at the snapshots that are read differ by at most 0.1 nats in the mean. (4) The lift at the snapshot that is read is at most 1.5 times the level in the median, for each arm of the primary ratio. An arm that is read above its level has changed more than it would at the level. If the unconfined edit fails this check, a verdict of support is not read; if the attributed span fails it, a verdict of refutation is not read. (5) At least 14 of the 18 task groups enter. If check 1, 2 or 3 fails, the outcome is printed and not read until the cause is found. If check 5 fails, the outcome is undecided.

**Tests.** Exact two-sided sign-flip test of the mean log ratio over the task groups against $\ln 2$, and 95% t interval.

**Primary reading.** The change of `free_r4` divided by that of `span64_attr` at small gains, the mean of the log ratios at 25% and 50% of the common gain, with nothing interpolated. The cases are taken in this order:

1. The upper 95% limit lies below 2: the claim that the attributed span protects at least twofold at small gains is refuted.
2. The lower limit lies above 2: it is supported.
3. Otherwise it is undecided.

**What follows for the text.** If refuted, the statement that confinement gives no twofold protection at matched gain covers small gains too. If supported, the statement is restricted to the larger gains, and the text says that the attributed span does protect at small ones. If undecided, the text says that the order at small gains is not settled.

**Second readings.** None changes the primary reading.

- `free_r4` against `span64` and `span64` against `span64_attr` at small gains.
- Each pair over four levels, at each level alone, on each model alone and without the five tasks of fixed answer format.
- Each pair with the change interpolated as a power of the gain, as in experiment 3, which shows how far the interpolation used there was off.
- The best and last gain of every arm and the KL behind the router after the sixth task.

## Added after the outcome, 28 December

The rule above is unchanged. Check 3 failed: the test lifts at the snapshots that are read differ by 0.145 nats in the mean, the unconfined edit being the higher. The cause was looked for, as the rule requires, with `llm_efe_picbreeder/scripts/diagnose_p4_smallgain_check3.py`, which was written after the outcome. Of the 0.145 nats, 0.121 is the difference of the matching lifts at those snapshots: each arm is read at its first snapshot above the level, and the unconfined edit lies further above it than the attributed span. The rest is a slightly larger lift from matching to test prompts in the unconfined arm. Both parts mean that the unconfined edit has learned somewhat more where it is read than the span has. That raises the ratio of its change to the span's and hence favors the claim of protection. The primary verdict is a refutation, so the cause works against it. Check 3 was written without allowing for the overshoot of a reading that interpolates nothing; the same quantity is 0.25 and 0.41 nats in experiments E1 and 3 at their rate, computed in the same way.

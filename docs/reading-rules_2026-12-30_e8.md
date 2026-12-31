# Experiment E8, the size of the span at equal gain: how the run is read (written 30 December 2026, before it was run)

The author approved the run on 30 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Purpose.** The editing paper's statement that confinement to SAE atoms does not halve the change on untouched skills at equal gain rests on one size of span, 64 atoms. E8 asks whether another size protects twofold.

**What is run.** Three new arms, `span16_attr`, `span256_attr` and `span1024_attr`, with seeds 42 and 137 and the 22 tasks per model. Each is `span64_attr` of E1 with 16, 256 or 1024 atoms, chosen by the same score of the gradient of the task loss. The router, the read matrix, the minibatches, the optimizer, the rates and the snapshots are those of experiment 3, and the unconfined edit is the stored one. The learning rate is not adjusted to the size. The hidden states have 1,152 and 2,304 dimensions, so that 1024 atoms span most of the space of the smaller model. The recomputed units are those of E7. The commands, run one at a time from the repository root after those of E7, are

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_span_size_gemma3_1b.yaml --num-threads 6
    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_span_size_gemma2_2b.yaml --num-threads 6

and then `llm_efe_picbreeder/scripts/analyze_p4_equal_gain_followups.py e8`. The expected time is about 4 hours.

**Known when this was written.** All results of experiment 3 and of E1 to E4 and E6. At 64 atoms the unconfined edit changes 0.86 [0.66, 1.13] times as much as the span at equal gain (E1). No attributed span of another size has been trained on either language model. The new arms have been run on tiny random models in the tests only.

**Checks, read first.** (0) All new, stored and recomputed units are present. (1) The recomputed units return the stored lifts and KL values at every snapshot, to a relative difference of 1e-6. (2) Each new arm starts from the same read matrix as `span64_attr` on every task and seed. (3) For each new arm, the test lift at its matched readings agrees with that of the unconfined edit within 0.1 nats. (4) For each new arm, at least 14 of the 18 task groups enter its ratio, a task entering if both arms gain 0.1 nats. If check 0, 1 or 2 fails, no outcome is read until the cause is found. If check 3 fails for a size, its outcome is printed and not read. If check 4 fails for a size, its outcome is undecided, and the best gains of the arms are reported.

**Tests.** The units are the 18 task groups of experiment 3, each the mean over the tasks, models and seeds that enter it. 95% t interval and exact two-sided sign-flip test of the mean log ratio against $\ln 2$, with Holm correction over the three sizes printed.

**Primary readings, one for each size.** The change on the T0 prompts of the unconfined edit divided by that of the span, at 25, 50, 75 and 100% of the lower of their two best lifts, the change being a power of the lift between two snapshots and proportional to its square before the first, as in E1. The cases are taken in this order:

1. The upper 95% limit lies below 2: the claim that a span of this size protects at least twofold at equal gain is refuted.
2. The lower limit lies above 2: it is supported.
3. Otherwise it is undecided.

Each verdict is written without qualification only if the reading with nothing interpolated at the whole common gain gives the same case. A size with a supported or undecided case is one size of four, the stored 64 among them, and the text says so.

**What follows for the text.** If all three are refuted, the editing paper says that no size from 16 to 1024 atoms protected twofold at equal gain in this setting. If a size is supported, the paper's title and main statement are restricted to the sizes that are not, and the supported size is reported with the reservation that it was one of three looked at. Mixed outcomes are stated size by size.

**Second readings.** None changes a primary reading. Each new span over the span of 64 atoms. The other readings of each primary pair, as in E1. The best and last gain of every arm, the number of task, model and seed combinations in which an arm never gains 0.1 nats, the relative norm of the edit and the change per squared norm.

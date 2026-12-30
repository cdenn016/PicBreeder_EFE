# Experiment E6, spans without SAE atoms at equal gain: how the run is read (written 30 December 2026, before it was run)

The author approved the run on 30 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Purpose.** A span of 64 SAE atoms chosen by the gradient of the task loss (`span64_attr`, E1) does not halve the change on untouched skills against an unconfined rank-4 edit at equal gain, though it changes less than a span of atoms chosen by activation. E6 asks whether it matters that the 64 directions are SAE atoms.

**What is run.** Two new arms with seeds 42 and 137 and the 22 tasks per model. `span64_pca_attr` takes its 64 directions by the rule of `span64_attr`,

$$s_j = \frac{1}{\sigma_j + 1} \, \frac{1}{n} \sum_{t=1}^{n} \lvert \langle g_t, u_j \rangle \rvert ,$$

among the principal components $u_j$ of the background hidden states at the hook layer instead of among the SAE decoder directions, where $\sigma_j$ is the spread of the background along $u_j$. The background is the off-topic text of the router's statistics, at most about 1,000 tokens, fewer than the model's width, so that the search is over the components along which it varies. `span64_rand` takes 64 random orthonormal directions, drawn anew for every task and seed. The router, the read matrix, the minibatches, the optimizer, the rates and the snapshots are those of experiment 3, and `span64_attr` is the stored arm of E1. Twelve stored units of E1 (Suite C1, seed 42) are computed again first, into a folder of their own. The commands, run one at a time from the repository root, are

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_attribution_gemma3_1b.yaml --seeds 42 --suites c1 --num-threads 6 --output-root llm_efe_picbreeder/outputs/paper4/p4_equal_gain_span_controls_check/gemma3_1b
    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_span_controls_gemma3_1b.yaml --num-threads 6

then both with `gemma2_2b` in place of `gemma3_1b`, and then `llm_efe_picbreeder/scripts/analyze_p4_equal_gain_span_controls.py`. The expected time is about 3 hours.

**Known when this was written.** All results of experiment 3 and of E1 to E4. In E1 the activated span changes 2.69 [2.05, 3.54] times as much as the attributed one at equal gain. The two new arms have been run on tiny random models in the tests only. No principal-component or random span has been trained on either language model.

**Checks, read first.** (0) All new, stored and recomputed units are present. (1) The recomputed units return the stored lifts and KL values at every snapshot, to a relative difference of 1e-6. (2) The new arms start from the same read matrix as `span64_attr` on every task and seed. (3) For each new arm, the test lift at its matched readings agrees with that of `span64_attr` within 0.1 nats. (4) For each new arm, at least 14 of the 18 task groups enter its ratio, a task entering if both arms gain 0.1 nats. If check 0, 1, 2 or 3 fails, the outcome concerned is printed and not read until the cause is found. If check 4 fails for an arm, its outcome is undecided, and the best gains of the arms are reported.

**Tests.** The units are the 18 task groups of experiment 3, each the mean over the tasks, models and seeds that enter it. 95% t interval and exact two-sided sign-flip test of the mean log ratio against 0, with Holm correction over the two comparisons printed.

**Primary readings, one for each new arm.** The change on the T0 prompts of the new arm divided by that of `span64_attr`, at 25, 50, 75 and 100% of the lower of their two best lifts, the change being a power of the lift between two snapshots and proportional to its square before the first, as in E1. A ratio above one means that the SAE span changes less. The cases are taken in this order:

1. The upper 95% limit lies below 1.25: the claim that the SAE span changes less by at least a factor of 1.25 is refuted.
2. The lower limit lies above 1: it is supported that the SAE span changes less.
3. Otherwise it is undecided.

Each verdict is written without qualification only if the reading with nothing interpolated at the whole common gain gives the same case.

**What follows for the text.** If both are refuted, the editing paper says that at equal gain a span of SAE atoms is not measurably more local than a span of the same size without them. If both are supported, it says that the SAE atoms are more local than these two alternatives and still not twofold more local than the unconfined edit. Mixed outcomes are stated arm by arm.

**Second readings.** None changes a primary reading. The random span over the principal-component span. The unconfined edit and the activated span over each new arm. The other readings of each primary pair, as in E1. The best and last gain of every arm, the relative norm of the edit and the change per squared norm.

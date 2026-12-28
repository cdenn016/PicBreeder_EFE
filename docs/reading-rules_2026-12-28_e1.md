# Experiment E1, atoms chosen by gradient attribution at equal gain: how the run is read (written 28 December 2026, before it was run)

**Purpose.** Experiment 3 (`p4_equal_gain`) found that an edit confined to 64 SAE atoms does not halve the change on untouched skills against an unconfined rank-4 edit at equal gain. Its atoms are the ones that the task's prompts activate more than off-topic text. A published editor chooses them instead by the gradient of the edit loss and reports that this is more local than a logit-difference rule at 64 features, 88.4 against 79.8 ([arXiv 2612.31107](https://arxiv.org/abs/2612.31107), Table 8). The question is whether a span chosen by the gradient protects at equal gain where the span chosen by activation does not.

**What is run.** A new arm, `span64_attr`, which differs from `span64` of experiment 3 in the choice of its atoms only. The router, the read matrix, the minibatches, the optimizer, the rates, the snapshots, the seeds 42 and 137 and the 22 tasks per model are those of experiment 3, and the unconfined edit is the stored one. With unit decoder directions $\hat d_j$ and the gradient $g_t$ of the task's training loss with respect to the hook activation of the unedited model, atom $j$ has the score

$$s_j = \frac{1}{\sigma_{\mathrm{off},j} + 1} \, \frac{1}{n} \sum_{t=1}^{n} \lvert \langle g_t, \hat d_j \rangle \rvert ,$$

where $t$ runs over the content tokens of the training prompts and $\sigma_{\mathrm{off},j}$ is the spread of latent $j$ on off-topic text. The 64 highest scores are taken. Twelve stored units per model (Suite C1, seed 42, arms `span64` and `free_r4`) are computed again first, into a folder of their own, to show that the stored units can be compared with new ones. The commands, run one at a time from the repository root, are

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_gemma3_1b.yaml --arms span64 free_r4 --seeds 42 --suites c1 --num-threads 6 --output-root llm_efe_picbreeder/outputs/paper4/p4_equal_gain_attribution_check/gemma3_1b
    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_attribution_gemma3_1b.yaml --num-threads 6

then both with `gemma2_2b` in place of `gemma3_1b`, and then `llm_efe_picbreeder/scripts/analyze_p4_equal_gain_attribution.py`. The expected time is about 1.5 hours.

**Known when this was written.** All results of experiment 3 and of its second analysis (`p4_equal_gain_reanalysis`). For the unconfined edit over the span chosen by activation, the reading written before that run gives 0.03 [0.02, 0.05]; the reading adopted after that outcome, with the change as a power of the gain, gives 0.34 [0.25, 0.45]; with nothing interpolated it gives 0.34 [0.27, 0.44] at the whole common gain and 0.72 [0.55, 0.94] over four levels; with the span interpolated and the unconfined edit not, 1.40 [1.02, 1.91]. The new arm has been run on tiny random models in the tests only. No atom has been chosen by the gradient on either language model.

**Checks, read first.** (1) All 44 new training units per model, the recomputed units and the stored units are present. (2) The recomputed units return the stored lifts and KL values at every snapshot, to a relative difference of 1e-6. (3) The new arm starts from the same read matrix as `span64` on every task and seed, and as `free_r4` at seed 137. (4) The test lift at the matched readings of the two arms agrees within 0.1 nats, as in experiment 3. (5) At least 14 of the 18 task groups enter the ratio, a task entering if both arms gain 0.1 nats. If check 1, 2, 3 or 4 fails, the outcome is printed and not read until the cause is found; if check 2 fails, the unconfined edit would have to be run again in the new campaign, about 50 minutes that need the author's go-ahead. If check 5 fails, the outcome is undecided.

**Tests.** The units are the 18 task groups of experiment 3, each the mean over the tasks, models and seeds that enter it. Exact two-sided sign-flip test of the mean log ratio against $\ln 2$ and 95% t interval.

**Primary reading.** The change on the T0 prompts of the unconfined edit divided by that of `span64_attr`, at 25, 50, 75 and 100% of the lower of their two best lifts, the change being a power of the lift between two snapshots and proportional to its square before the first. This is the reading that the draft prints for the span chosen by activation. The cases are taken in this order:

1. The upper 95% limit lies below 2: the claim that the attributed span protects at least twofold at equal gain is refuted.
2. The lower limit lies above 2: it is supported.
3. Otherwise it is undecided.

The verdict is written without qualification only if the reading with nothing interpolated at the whole common gain gives the same case. If it does not, the text says that the verdict depends on the reading and gives both.

**What follows for the text.** If the claim is refuted, the equal-gain statement covers atoms chosen by activation and by the gradient. If it is supported, the editing paper becomes a comparison of the two rules. If it is undecided, the statement covers atoms chosen by activation only, and says so.

**Second readings.** None changes the primary reading.

- `span64` divided by `span64_attr` at equal gain, under the same readings: whether the attributed span changes less than the activated one.
- The other readings of the primary pair (without interpolation over four levels, the span interpolated, each level alone, each model alone, without the five tasks of fixed answer format), the relative norm of the edit and the change per squared norm.
- The best and last gain of every arm, the number of atoms that the two rules share, and the KL, WikiText-2 KL and top-1 accuracy behind the router after the sixth task.

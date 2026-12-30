# Experiment E3, both edits trained to preserve other outputs: how the run is read (written 29 December 2026, before it was run)

**Purpose.** Experiment 3, E1 and E2 compare edits that are trained on the loss of the task alone. A published editor adds a loss that keeps the model's distribution on unrelated prompts, the KL divergence with weight 1.0, and leaves that term outside its confinement so that it can oppose changes elsewhere ([arXiv 2612.31107](https://arxiv.org/abs/2612.31107), Appendix H). A comparison of a confined with an unconfined edit that has no such term does not show whether confinement protects when both edits are trained to protect. The question is whether the span of 64 atoms chosen by the gradient changes less than half as much as the unconfined rank-4 edit at equal gain when both are trained with the preservation loss.

**What is run.** Two new arms: `free_r4_pres`, which is `free_r4` of experiment 3, and `span64_attr_pres`, which is `span64_attr` of E1, each with the loss

$$L = L_{\mathrm{task}} + \beta \, \frac{1}{\lvert M \rvert} \sum_{(x,t) \in M} \mathrm{KL}\left( p_{\mathrm{base}}(\cdot \mid x_{\le t}) \, \Vert \, p_{\mathrm{edit}}(\cdot \mid x_{\le t}) \right),$$

where $\beta = 1$ and $M$ is the last four positions of 12 passages drawn at every step from the 32 WikiText-2 training passages that the background statistics and the router already use. None of them is an evaluation prompt. The edit is applied to these passages with the gate held at 1, as it is when the change is measured; the task loss keeps the training gate of experiment 3. The passages are drawn by a generator of their own, so that the task's minibatches are those of the stored runs, and the gradient of the sum is clipped at norm 2 as before. The router, the atoms, the read matrices, the optimizer, the rates, the steps, the snapshots, the seeds 42 and 137 and the 22 tasks per model are those of experiment 3 and E1. The edits without the loss are the stored ones.

**What is not run.** The editor cited above also passes the gradient of its edit loss through the encoder Jacobian of the selected latents (its equation 60), which is zero on a token that activates none of them. On the Gemma Scope dictionaries used here, the 64 attributed atoms of a Suite C1 task have 1.09 (Gemma-3) and 1.18 (Gemma-2) atoms active per token of its training prompts in the mean, and none is active on 57% and 53% of the tokens (`llm_efe_picbreeder/scripts/measure_p4_atom_activity.py`). That editor trains a dictionary of its own, places a LoRA adapter at another point, and adds a drift term and a weight-decay term. E3 therefore tests the effect of a preservation loss of one term, and no statement about that editor follows from it.

Twelve stored units per model (Suite C1, seed 42, arms `free_r4` and `span64_attr`) are computed again first, into a folder of their own. The commands, run one at a time from the repository root, are

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_gemma3_1b.yaml --arms free_r4 span64_attr --seeds 42 --suites c1 --num-threads 6 --output-root llm_efe_picbreeder/outputs/paper4/p4_equal_gain_preservation_check/gemma3_1b
    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_equal_gain.py --config llm_efe_picbreeder/configs/p4_equal_gain_preservation_gemma3_1b.yaml --num-threads 6

then both with `gemma2_2b` in place of `gemma3_1b`, and then `llm_efe_picbreeder/scripts/analyze_p4_equal_gain_preservation.py`. The expected time is about 3.5 hours, from the times of the E1 run and a measured extra 0.35 and 0.48 s per training step for the loss on the two models. That measurement was made with a rate of zero and shows nothing about any outcome.

**Known when this was written.** All results of experiment 3, of its second analysis, of E1 and of E2. E1's primary reading, the unconfined edit over the span chosen by the gradient, is 0.86 [0.66, 1.13], and E2 refuted twofold protection at small gains. The preservation loss has been run on tiny random models in the tests only. No edit has been trained with it on either language model. The activity of the atoms quoted above concerns the dictionaries and was measured without training.

**Checks, read first.** (1) All 88 new units per model, the recomputed units and the stored units are present. (2) The recomputed units return the stored lifts and KL values at every snapshot, to a relative difference of 1e-6. (3) Each new unit starts from the read matrix and from the task loss of the first step of its stored counterpart, and at seed 137 the two new arms share one read matrix. (4) The test lift at the matched readings of the two new arms agrees within 0.1 nats. (5) At least 14 of the 18 task groups enter the ratio, a task entering if both arms gain 0.1 nats. If check 1, 2, 3 or 4 fails, the outcome is printed and not read until the cause is found. If check 5 fails, the outcome is undecided.

**Tests.** The units are the 18 task groups of experiment 3, each the mean over the tasks, models and seeds that enter it. Exact two-sided sign-flip test of the mean log ratio against $\ln 2$ and 95% t interval.

**Primary reading.** The change on the T0 prompts of `free_r4_pres` divided by that of `span64_attr_pres`, at 25, 50, 75 and 100% of the lower of their two best lifts, the change being a power of the lift between two snapshots and proportional to its square before the first. This is the primary reading of E1. The cases are taken in this order:

1. The upper 95% limit lies below 2: the claim that the attributed span protects at least twofold at equal gain, when both edits are trained with the preservation loss, is refuted.
2. The lower limit lies above 2: it is supported.
3. Otherwise it is undecided.

The verdict is written without qualification only if the reading with nothing interpolated at the whole common gain gives the same case. If it does not, the text says that the verdict depends on the reading and gives both.

**What follows for the text.** If refuted, the statement that confinement gives no twofold protection at matched gain holds also for edits trained to preserve outputs on off-topic text. If supported, that statement is restricted to edits trained on the task loss alone, and the text says that the attributed span does protect when the loss is added. If undecided, the statement is restricted to edits trained on the task loss alone, and the text says that the case with a preservation loss is not settled.

**Second readings.** None changes the primary reading.

- Each new arm against its stored counterpart without the loss, to show whether the loss lowers the change at equal gain in each family.
- `span64_attr` without the loss divided by `free_r4_pres`, to show whether the loss does more for the unconfined edit than the span does without it.
- The other readings of the primary pair (without interpolation over four levels, the span interpolated, each level alone, each model alone, without the five tasks of fixed answer format), the relative norm of the edit and the change per squared norm.
- The best and last gain of all four arms, the preservation loss at the first and the last steps, and the KL, WikiText-2 KL and top-1 accuracy behind the router after the sixth task. The WikiText-2 passages of that measurement are from the validation and test splits.

## Added after the outcome, 29 December

The rule above is unchanged. All five checks passed, and the recomputed stored units returned the stored values exactly. The primary ratio is 0.89, 95% CI [0.69, 1.15], over the 18 task groups, and the reading without interpolation at the whole common gain gives 0.73 [0.56, 0.95]. The claim that the attributed span protects at least twofold at equal gain, when both edits are trained with the preservation loss, is refuted. As in E1, the reading with the unconfined edit at whole snapshots and the span interpolated gives more than 2 (2.65 [2.02, 3.47]). Among the second readings, the loss changes little at equal gain: the change without it divided by the change with it is 1.02 [0.98, 1.05] for the unconfined edit and 1.10 [1.05, 1.16] for the attributed span. The numbers are those of `p4_equal_gain_preservation/P4_PRESERVATION_REPORT.md` on the author's computer.

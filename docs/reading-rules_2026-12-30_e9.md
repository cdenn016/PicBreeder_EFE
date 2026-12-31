# Experiment E9, the router without its anchors on the base skills: how the run is read (written 30 December 2026, before it was run)

The author asked for the run on 30 December 2026 ("Test without examples"). A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Purpose.** The router of the editing experiments keeps one key per task and one anchor for each of the eight base skills. A token is edited if the excess of its best task score over that task's threshold is positive and larger than 0.85 times the best excess of an anchor (`t0_anchor_gamma`). The anchors are fitted on prompts of the base skills, and the change that an edit causes is measured on other prompts of the same skills. A review of 30 December (finding A1) points out that the editing paper does not say so, and that its statement that the router is what keeps the change low therefore has no control. E9 asks whether the router keeps the change low without the anchors.

**What is run.** No module is trained. The 48 stopped streams of protocol 11 (`outputs/paper4/p4_stopped_stream`: eight splits, both models, the span of 64 atoms chosen by activation, the unconfined edit and the LoRA, six tasks each) are built again from their stored modules and read three ways: (a) behind the router as stored; (b) behind the same router with `t0_anchor_gamma` set to zero, so that the anchors are ignored and a token is edited wherever the best task excess is positive; (c) with each of the six modules held open on every token in turn, without a router. Measured are the KL on the 128 T0 prompts after the sixth task, in float32, the test lift of the six tasks behind the router, and the tokens on which the router opens. The command, one model at a time from the repository root, is

    C:/anaconda/python.exe llm_efe_picbreeder/scripts/run_p4_router_anchors.py --config llm_efe_picbreeder/configs/p4_stopped_stream_gemma3_1b.yaml --num-threads 6

then with `gemma2_2b`, then `--analyze`. The output goes into the new folder `llm_efe_picbreeder/outputs/paper4/p4_router_anchors`. The expected time is 1 to 2 hours.

**Known when this was written.** All results of protocol 11 and of the equal-gain experiments. With the anchors, the mean KL on T0 of the stopped streams lies between 0.031 and 0.101 nats over the two models and three edits, and in the one stored unit that was looked at the router opened on 225 of 2,174 tokens. No stream has been read without anchors, and no stored module has been held open on the T0 prompts of the stopped stream. The new script has been run on tiny random models in the tests only.

**Checks, read first.** (1) All 48 streams are read, and the source units are those of the stored campaign. (2) Reading (a) returns the stored KL on T0 and the stored mean lift to a relative difference of 1e-6. (3) Without anchors every token that the router opened with them is still open and goes to the same task, and the three edits of a split open on the same tokens. If check 1 or 2 fails, no outcome is read until the cause is found. If check 3 fails, the outcome is printed and not read.

**Tests.** The units are the eight splits, each the mean over the two models of the logarithm of the ratio. 95% t interval, and an exact two-sided sign-flip test of the mean against $\ln 0.5$.

**Primary reading.** For each of the three edits, $\rho$ is the KL on T0 behind the router without anchors divided by the mean, over the six modules of the stream, of the KL with that module held open. The router applies at most one module to a token and the held-open reading applies one module to every token, so that $\rho$ is the factor by which gating reduces the change. The cases are taken in this order:

1. The lower 95% limit of $\rho$ lies above 0.5 for some edit: the claim that the router without anchors at least halves the change is refuted.
2. The upper limit lies below 0.5 for all three edits: it is supported.
3. Otherwise it is undecided.

**What follows for the text.** The paper states the anchors in every case. If the claim is supported, it says that the router keeps the change low also without them, and gives the KL with and without. If it is refuted or undecided, the paper drops the router from the statement of what keeps the change low and reports the run.

**Second readings, described only.** None changes the primary reading. The KL without anchors divided by the KL with them; the share of T0 tokens opened with and without; the test lift with and without; and, without anchors, the unconfined edit over the span and the LoRA over the span.

## Added during the run, 30 December

The rule above is unchanged. The first start stopped after five of the 48 streams on a fault of the new script, which left the LoRA attached after its held-open reading, so that the next LoRA stream could not attach its own. The fault was fixed, the five streams were set aside and the run was started over. No outcome had been read.

## Outcome, 30 December

All 48 streams were read and all three checks passed. The anchored reading returns the stored KL and lift exactly. Case 1 of the rule applies: the claim that the router without anchors at least halves the change is refuted. The ratio of the KL without anchors over the mean KL with one module held open is 0.57 [0.51, 0.64] for the span, 0.67 [0.56, 0.81] for the unconfined edit and 0.78 [0.68, 0.89] for LoRA over the eight splits. With the anchors it is 0.15 [0.12, 0.20], 0.20 [0.14, 0.28] and 0.23 [0.17, 0.29].

Described only. The KL without anchors over the KL with them is 3.76 [3.11, 4.55], 3.40 [2.71, 4.27] and 3.46 [2.93, 4.08]. The router opens on 11.7% of the T0 tokens with anchors and 40.3% without on Gemma-3-1B, and on 12.4% and 39.4% on Gemma-2-2B. Without anchors the unconfined edit over the span is 0.78 [0.57, 1.08] (0.87 [0.55, 1.36] with them) and LoRA over the span 0.44 [0.35, 0.57] (0.48 [0.39, 0.60]). The full report is `llm_efe_picbreeder/outputs/paper4/p4_router_anchors/E9_REPORT.md`, which is not tracked.

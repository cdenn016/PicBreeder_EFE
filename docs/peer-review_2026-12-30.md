# Peer review of the editing and measurement papers for TMLR, 2026-12-30

This is a referee report on the two drafts in the vault at commit c5bd6a2 (Vault#325): `manuscripts/sae_span_editing/main.tex`, "Confining Continual Edits to Sparse-Autoencoder Atoms" (the editing paper), and `manuscripts/evolved_network_measurement/main.tex`, "What Do Counts of Distinct Feature Maps Say About How a Network Was Found?" (the measurement paper). Code and reading rules were read at PicBreeder_EFE commit 0983e0f. Line numbers refer to those commits. Code and documents are named without their folders; they are under `llm_efe_picbreeder/`, `scripts/`, `src/` and `docs/`. Findings are numbered A for the editing paper and B for the measurement paper, so that they are not confused with the runs E1 to E8 and M1 to M8. The thread that wrote this report did not write the drafts. Two reviewer agents, one for each paper, read the text, the rules and the code, and I then checked their main findings in the files. No adjudication was run. No model was trained, and no experiment or test suite was run.

The evidence is of three kinds, and each finding says which it uses. The first is a tracked file: a manuscript, the code, a reading rule or an earlier audit. The second is a copy of a result report that a working session placed in the project files (`P4_ATTRIBUTION_REPORT.md` for E1, `P4_SMALLGAIN_REPORT.md` for E2, `P4_PRESERVATION_REPORT.md` for E3, `M1-M3_reports.md`). These copies are not in git, and I did not compare them with the originals. The third is my own inference. What I could not check is listed near the end.

The questions are TMLR's two acceptance criteria, whether the claims are supported by accurate, convincing and clear evidence, and whether some of TMLR's audience would be interested ([criteria](https://jmlr.org/tmlr/acceptance-criteria.html), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html)). The guide lets a gap be closed by more evidence or by claiming less, and it does not require novelty.

## Verdict

| Paper | Claims supported by the evidence? | Of interest to TMLR readers? | As it stands | After the required changes |
| --- | --- | --- | --- | --- |
| Editing | No | Yes | Leaning reject | Leaning accept |
| Measurement | No | Yes, a narrower group | Leaning reject | Leaning accept |

The central result of each paper survives the review. The editing paper's refutation of twofold protection at matched gain holds under every primary reading that I could check. The measurement paper's cautious reading, that gaps against trained twins mostly register sparsity and that bred networks lead graphs of their own parts by a small amount in the mean, holds as well. What fails are statements around these results, and each can be repaired by changing text, by reading stored results again or by dropping a sentence. Neither paper needs a new training run to be submitted.

## The editing paper

### Summary of contributions

The paper asks whether restricting a rank-4 edit of the residual stream to a span of SAE decoder directions protects behavior that the edit was not asked to change, when the confined and unconfined edits share router, storage, data and optimizer. At matched held-out gain, twofold protection is refuted for atoms chosen by activation (0.34, interval [0.25, 0.45]) and by the gradient (0.86 [0.66, 1.13]), and stays refuted at small gains, under a preservation loss and at 16, 256 and 1,024 atoms. At equal gain the atoms change the base skills about six times less than principal-component or random spans of the same size. For edits stopped on validation data and carried through a stream of six tasks the question is left open.

### Claims and evidence: no, not as submitted

The negative claim is supported. It also holds with nothing interpolated at the whole common gain (0.66 [0.50, 0.88] for gradient atoms) and without the five fixed-format tasks (0.82 [0.59, 1.13] in E1). The statement about what does keep the change low, one sentence about the construction of the two edits, the edit equation, two settings and the completeness of the table of readings are not supported or are wrong.

### Audience: yes

Several published editors confine a write to SAE directions on the expectation tested here, and a test at matched gain with a prespecified bar is useful to them whichever way it comes out.

### Changes required before submission, in order of weight

#### A1. The router is fitted with anchors on the base skills, and the paper does not say so

Every routed arm registers one anchor for each of the eight base skills, fitted on other prompts of the same skills on which the change is later measured, and a module opens only if its task score exceeds 0.85 times the best anchor score (`run_p4_equal_gain.py:505-508`, `p4_runner_core.py:2507-2520`, `trigger_routing.py:1595-1597`, `t0_anchor_gamma: 0.85` in the equal-gain configurations). Protocol 3 lists the anchors among the things held equal. The earlier merged draft disclosed them and said that "this asymmetry favors the grafts on the $T_0$ part" (`sae_span_grafting/main.tex:1083`). The new paper has neither. Comparisons between routed edits are not affected, since all of them share the router. The statements about the router are: line 102, "Routing and separate storage already do a large part of the work", and line 328, "What we find to keep the change low is the router, storage of its own for each task and training that stops in time". Line 102 also rests on a comparison with O-LoRA after equal numbers of steps at very different gains (Table 1, -2.57 against +0.65 nats on Gemma-3-1B), which is the kind of comparison that line 104 rejects. Basis: tracked files.

Describe the router with its anchors, and either remove it from the conclusion or test it without them. The anchors enter neither training, where the weight comes from `score_single_task` (`trigger_routing.py:1519-1541`), nor the choice of the stopping step, which is made with the module held open (`run_p4_stopped_stream.py:303`). Evaluating the stored stream modules again with `t0_anchor_gamma` set to zero therefore answers the question without training.

#### A2. The number of extrapolated readings is not stated, and Table 2 does not give every reading

In E1 the square law of small edits was used in 244 of 336 readings of the unconfined edit and in 76 of the confined one, and in E3 in 241 and 75 (report copies; the first arm is the unconfined edit, `analyze_p4_equal_gain.py:135-142`). Most of the unconfined edit's primary readings are therefore extrapolated from a later snapshot. The paper states the rule (line 133) and draws the dotted continuation in Figure 1, but gives no count. State it beside the primary ratio, and give the uninterpolated readings more room, since they carry the verdict without the assumption.

Line 139 and the caption of Table 2 say that every reading made is given. These are missing. With the preservation loss, the unconfined edit at whole snapshots and the span interpolated gives 2.65 [2.02, 3.47], wholly above two (`reading-rules_2026-12-29_e3.md`). At a quarter of the common gain with nothing interpolated, gradient atoms give 3.85 [2.91, 5.09] (`reading-rules_2026-12-28_e2.md`); E2 was designed to settle this and did. The readings without the fixed-format tasks are 0.35 [0.24, 0.49] in experiment 3 (`audit-results_2026-12-23b_investigator-reports.md:4247`), 0.82 [0.59, 1.13] in E1, 0.75 [0.54, 1.03] for gradient and 0.68 [0.47, 0.99] for activation atoms in E2 and 0.85 [0.63, 1.14] in E3 (report copies), and the same audit file records 1.67 [1.20, 2.32] as the reading most favorable to the span on those 14 groups (line 3676). No primary verdict changes. Add the rows or call the table a selection, and put the 2.65 beside the other favorable readings at line 169. Basis: tracked files and report copies.

#### A3. The matched-gain result is about a module held open, and the stream intervals cover six fixed tasks

The equal-gain ratios are computed task by task with the module held open on every token, "such that the router plays no part" (line 131). The title speaks of continual edits, and the abstract introduces edits "stored one per task behind a router" just before it gives these ratios. What they measure is the change that one task's write causes when it is forced open on base-skill prompts. Say so in the abstract. The sequential, routed evidence is the stopped and tuned streams, both undecided. Their intervals are over eight divisions of the cases of the same six tasks, so they carry no variation between tasks; protocol 11 lists this as an open risk, and the paper should say it. The gain in the stream is measured behind the router (`run_p4_stopped_stream.py:378`) and the gain of Section 4 with the module held open, which the text should also say. Basis: tracked files.

#### A4. The two edits do not start from the same read matrix at seed 42

Line 73 says that they do. `module_seed` (`run_p4_equal_gain.py:273-285`) gives the unconfined edit the span's seed only when the seed differs from the registered 42, and protocol 3 says the same. At seed 42 the two differ (step times 31 plus 64 against step times 43 plus 4 on the stream tasks, which coincide on task 5 only). This covers half of the equal-gain runs, all of E2, which used seed 42 alone, and the equal-steps runs. Reword the sentence and report the primary ratios on seed 137 alone, where the matrix is shared, from the stored units. Training the E2 unconfined edit again with the span's matrix would remove the difference and is optional. Basis: tracked files.

#### A5. Equation 1 and two settings do not describe the code

Equation 1 has $\tanh(\lVert u \rVert / \lVert h_t \rVert)$. The code computes $\Delta h_t = \lVert h_t \rVert \tanh(\lVert u \rVert) u / \lVert u \rVert$ with $u = g_t v_t$ (`sae_span_graft.py:217-262`, `dynamic_sae_graft.py:479`, `rho_cap: 1.0`). As printed, a small edit is $g_t v_t$; in the code it is $\lVert h_t \rVert g_t v_t$, so every edit differs in size by the norm of the hidden state. Line 81 says that the activation statistics of the background are those of 32 passages of WikiText-2. The code computes them, and $\mu$, from the first 16 and keeps the other 16 to set router thresholds (`trigger_routing.py:112-130, 185-202`, `benchmark_suites.py:973`). Line 321 says that the preservation loss draws 12 passages at each step. It draws one batch, which is 12 on Gemma-3-1B and 8 on Gemma-2-2B (`run_p4_equal_gain.py:872` and the configurations). Basis: tracked files.

#### A6. A value computed with the rejected interpolation rule is printed

Line 282 gives 4.64 [2.65, 8.15] for the gradient-direction span when matched on the test gain. `at_equal_test_gain` in `diagnose_p4_gradient_span_check3.py:47` calls `read_at`, which takes the logarithm of the change as linear in the gain. Section 4.1 rejects that rule because it returns 0.03 where the corrected rule returns 0.34. The per-model values 7.65 and 3.05 in the E7 reading rule come from the same function. Compute it again with `read_power` from the stored curves, or delete it. The argument that counts the claim as supported does not depend on it. Basis: tracked files.

#### A7. Two planned arms are not reported

Protocol 3 planned a slowed unconfined edit and a routed LoReFT-style edit, and listed the slowed comparison in its second family of tests. Neither appears. The audit of 23 December records that the slowed comparison failed its check and reads 0.46 under the old interpolation and 1.97 under the corrected one, and that LoReFT against the span is 1.54 [0.79, 2.98] (`audit-results_2026-12-23b_investigator-reports.md:3535-3539, 3678`). Report them, or say that they were run and why they are left out. Basis: tracked files.

#### A8. The experiment cannot be reconstructed from the text

The paper names none of the tasks or base skills, shows no prompt, and gives no SAE release identifiers, no initialization of $V$ (Gaussian with standard deviation $0.05/\sqrt{d}$, `dynamic_sae_graft.py:336-342`), no gradient clipping and no LoRA alpha, and it does not specify the router's key or gate. All 40 cases of the logic task have answers that open "Therefore, by" (`benchmark_suites.py:1191`), and four tokens are scored, which the reader needs in order to judge a constant answer of 35.5% against the span's 37.4% accuracy. An appendix with tasks, settings and router, and an anonymized code supplement, would settle this. Basis: tracked files.

### Changes that would strengthen the paper

Show the gradient atoms in Figure 1, which now shows only the weaker activation-chosen span. Cite and discuss the representation-finetuning family, which the unconfined edit resembles ([ReFT](https://arxiv.org/abs/2404.03592)), and the evidence that SAE directions are not competitive for steering together with the reply to it ([AxBench](https://arxiv.org/abs/2501.17148), [Jørgensen and Hansen](https://arxiv.org/abs/2605.31183)). Shorten the abstract, which is one paragraph of more than 400 words. Move the detailed SAE-Locked LoRA figures from the introduction to related work. A run on a standard editing benchmark (E5) would widen the claim; without it the claim should stay as limited as line 326 makes it.

Broader impact: I see no concern.

## The measurement paper

### Summary of contributions

The paper asks what counts of distinct feature maps and three related measures respond to. It shows that the gap between evolved networks and dense trained twins shrinks from 0.71 to 0.03 in the concept networks as the counting rule leaves out copies and relays. It then compares 150 bred networks with graphs of their own parts and finds a lead of a composite over rewirings (0.25 [0.15, 0.35]), which halves against rewirings with similar pictures (0.12 [0.04, 0.20]) and which also appears in networks bred at random (0.14 [0.04, 0.24]). For networks from the authors' own searches the result is undecided, and the claim that bred networks forget at most half as much as their rewirings is refuted.

### Claims and evidence: no, not as submitted

The comparisons are well designed and the conclusions are mostly guarded. The unit of the headline effect is wrong, one comparison omits a control that the author had already run, the forgetting paragraph differs from the earlier account of the same runs, and several statements do not match their sources.

### Audience: yes, a narrower group

Readers who work on CPPNs, open-ended search and fractured or factored representations need to know that counts against trained twins mostly register sparsity. The group is small, which TMLR's second criterion allows.

### Changes required before submission, in order of weight

#### B1. The lead is not a quarter of a standard deviation of the composite

The composite is the mean of four differences, each divided by its own standard deviation between the rewirings of one network (`run_human_bred_control.py:146-160, 572`). The mean of four standardized terms has a smaller standard deviation than each term, so "a quarter of a standard deviation above rewirings" (abstract) and the same phrase at lines 36 and 264 are wrong for the composite. The script prints the composite's own value ("pooled SD of the composite within rewirings", line 617), which is in neither git nor the report copy. I estimate 0.48 from the between-family standard deviation of 0.638 (`M1-M3_reports.md`), three rewirings and the spread ratio of 1.19 for the first fifty networks (`efe_picbreeder/main.tex:1245`), as $0.638/\sqrt{1.19^2 + 1/3}$. This is an inference that mixes a ratio from 50 networks with a standard deviation from 150. On it the lead is about half of a composite standard deviation and the bound of 0.20 about 0.4 of one. The decision rule is unaffected, since it was stated in the composite's units.

Print the composite's standard deviation and state the lead in it, or name the unit as the mean of single-measure standard deviations. The caption of Table 3 also needs correcting. The growth row (0.52, 0.15) and the random-graph row (-2.56) are in the standard deviations of growths and of random graphs, not of rewirings (line 572). The degree-preserving lead is in its own unit too, so that the difference of 0.016 at line 215 subtracts two units (`run_degree_preserving_control.py:217-233`). Basis: tracked files, one report copy and inference.

#### B2. "Refuted" will be read as "no lead"

A lead of 0.12 [0.04, 0.20] is called refuted and one of 0.14 [0.04, 0.24] supported. The rule is clear, was written before the run and should stand; I do not ask for the rewirings to be drawn again. A reader of the abstract will take "a lead over such rewirings is refuted" to mean that there is none, while the interval excludes zero. Give the estimate and interval first and then say that a lead of 0.20 or more is excluded, narrowly (upper limit 0.199). Basis: tracked files.

#### B3. The concept networks' lower share against their rewirings is given without its known explanation

Line 166 reports that concept networks have a smaller share of distinct maps than their rewirings, 0.775 against 0.830 (the difference is -0.052 [-0.073, -0.032] in the report copy). An earlier draft of the language-model study recounted the same kind of comparison and traced the greater part of it to identity units with one input, which the add-node mutation creates and a rewiring seldom leaves in place (the vault's `manuscripts/llm_efe_picbreeder/main.tex:669`). With such units left out on both sides the evolved networks were no longer lower (0.010 higher [-0.015, 0.034], against 0.078 lower before). With all identity units left out they remained lower by 0.035 [0.013, 0.057], and with single-input ones contracted before rewiring by 0.029 [0.004, 0.054]; under neither of these two counts was a lower share detected once networks with a unit on no path were also left out. The new paper drops all of this. Disclose it, or count the stored concept networks and rewirings again without relays under the paper's own rule and report that. Basis: tracked files and report copy.

#### B4. The forgetting paragraph

Line 252 says that bred networks reached 62% of their targets and rewirings 71%. The earlier draft gives 56% and 69% for the 45 tested networks (`efe_picbreeder/main.tex:743`). The analysis script also prints a mean over all runs of each group (`analyze_human_bred_forgetting.py:219-228`), which may be where 62 and 71 come from (inference). Check the stored report. The paragraph also drops caveats that the earlier draft stated: bred networks were trained longer (177 against 166 steps per target), 20 of the 90 rewiring tasks were larger than a bred network's task could be (on the 28 strictly matched networks the factor is 1.5 [0.80, 2.7]), the error is divided by the change that the task asks for, and the runs had ten cycles, a cap of 300 steps and a threshold of 0.003.

The sentence that the three released networks forget less than their dense twins "under this protocol" is not accurate. Those runs had thirty cycles (`efe_picbreeder/main.tex:709`), and their twin is the source's GELU network of eight layers of 64 units, not the twin of matching layer widths that this paper calls dense. For the skull and the butterfly that twin reaches 34 to 37 dB, below the paper's own parity bar of 38 dB (`sweeps-and-cyclic-forgetting_2026-12-21.md:86`). The refutation of "at most half" is not affected. Basis: tracked files.

#### B5. Statements that do not match their sources

Line 127 says "The same plan predicted" that networks harder to fit reuse more. The prediction is H4 of the factorial plan of 11 December. That plan was replaced, after its pilot, by the plan of 15 December, whose factorial is the one reported and which contains no such prediction (`prereg-factored-representation-factorial_2026-12-11.md:17`, `prereg-selection-vs-growth-factorial_2026-12-15.md:3`). The 13 networks are ten heroes and three object genomes. The paper gives only the correlation for the share. On the ten heroes the raw count of maps correlates in the predicted direction, weakly (Spearman -0.21, p = 0.56, `PUBLICATION_ROADMAP.md:70`).

The random-graph values at line 127, 0.70 and 1.22 against 0.68 and 1.25, are from the run with RGB output, while the heroes are HSV. In HSV they are 0.69 against 0.71 and 1.16 against 1.30 (`efe_picbreeder/main.tex:626`). The "0.65 against 0.94 per live unit" that follows belongs to another set of random graphs, five per seed with 74 connections (line 628 of the same file), which the text does not say.

Line 75 describes a column sweep as moving the weights that leave one unit. The code moves a whole column of the layered weight matrix along a dense random direction (`layerize.py:1160, 1173-1200`), which changes connections that the sparse network does not have, and the column may belong to a copy. Describe it so. Basis: tracked files.

#### B6. The methods cannot be reconstructed

The paper does not say how the twins were trained, how the forgetting test was set up or what the selector and search settings were beyond a sentence each, and it mentions a factorial, five selectors and a sparse twin (lines 122 and 127) that it never defines. An appendix of settings and an anonymized code supplement would settle this. Basis: tracked files.

### Changes that would strengthen the paper

No figure shows a network or a picture. A bred network with its rewirings, a picture-matched rewiring and a network from a search would let the reader see what is compared.

The measures do not separate the three released networks, which are the reference examples of the property (line 174), the share falls under plain duplication (line 73), and symmetry energy goes the other way in the random-bred networks (line 240). The paper says each of these and still calls a lower share and a positive composite "more reuse". Name the composite by what it computes, or test it against human ratings of feature maps on a few dozen networks.

"About half of it goes with the pictures" (line 36) holds for the composite, and by Table 3 a little more than half of the drop is the jitter term (0.35 to 0.06), while the two shares keep their lead (0.44 and 0.66 against 0.46 and 0.73). Since the title asks about counts, the introduction should say that the lead in the counts does not go with the pictures.

The first sentence of the abstract states the finding of Kumar et al. as fact; attribute it. Give the sensitivity to the 0.98 correlation threshold, and the composite without sweeps that change nothing for the matched, random-bred and searched comparisons, as the earlier draft did for rewirings and growths. State the licenses of the two datasets.

Broader impact: I see no concern.

## Runs and re-analyses that a finding would use

The sizes are for the author's decision. None has been started. Where no source is named, the size is my rough guess and not a measurement.

| Run or re-analysis | Finding | Size | Needed to submit? |
| --- | --- | --- | --- |
| Evaluate the stored stream modules again without anchors | A1 | about 1 h | Only if the router claim stays. A rerun of the whole stream is 6 to 7 h (protocol 11) |
| Primary ratios on seed 137 alone | A4 | minutes, stored units | Yes, or reword only |
| E2 unconfined edit with the span's read matrix | A4 | about 2 h | No |
| Gradient-direction ratio at matched test gain with `read_power` | A6 | minutes, stored curves | Yes, or delete the value |
| CounterFact benchmark (E5) | scope | about 10 h and a loader (`rework-plan_2026-12-28.md`) | No |
| Read the composite's standard deviation from the stored report | B1 | none | Yes |
| Concept networks against rewirings without relays | B3 | minutes, stored genomes | Yes, or disclose the earlier recount |
| Shares at other correlation thresholds | strengthening | under 1 h | No |
| Concept networks grown with random parents (M4 of the rework plan) | scope | 1 to 1.5 h (`rework-plan_2026-12-28.md`) | No |
| About 250 searches in place of 50 | scope | about 15 h, scaling the 3 h planned for 50 (`reading-rules_2026-12-28_m1-m2.md`) | No |

## Submission mechanics

Both drafts use the TMLR style, name "Anonymous authors", and contain no link or name that identifies the author. Both main texts are within 12 pages. TMLR allows preprints, and a submission must not link to a version that is not anonymous. The vault and the code repository are public and carry the drafts, and this report is public in the code repository as well, so a reviewer who searches can find the author. Neither paper has a statement about code. Both lean on plans "written down before" the runs that are not in a public registry, which an anonymized supplement with the dated plans and code would help with. The references were checked against their sources on 30 December by another session, and I did not check them again.

## What was not checked

The result files are on the author's computer and not in git. Beyond what the report copies contain, I could not check the report of experiment 3 (its primary ratio was recomputed by the audit of 23 December), the stopped stream and Table 3 of the editing paper, the reports of E6 and E8 and most of E7, the equal-steps table and the appendices, or the constant-answer and unedited accuracies. For the measurement paper I could not check the reports of M6, M7, M8 and protocol 8 (the lead of 0.251 over rewirings does appear in the M1-M3 copy), the forgetting numbers or the released networks' percentiles. No claim about tokens was verified with a tokenizer.

## For the author to confirm

1. The composite's pooled standard deviation in the stored `human_bred_control` report (B1).
2. Which stored report gives 62% and 71%, and which 56% and 69% (B4).
3. That the stored stream modules are complete enough to be evaluated again without anchors (A1).
4. The square-law counts and the omitted readings against the original E1, E2 and E3 reports (A2).
5. Whether the released networks' forgetting factors come from the runs with thirty cycles (B4).

## What has to be fixed before submission

The editing paper is leaning reject as it stands, and leaning accept once these are done, in order of weight.

| # | Fix | Cost |
| --- | --- | --- |
| A1 | Disclose the router's anchors on the base skills, and drop or test the router claim | text, or about 1 h |
| A2 | State how many readings are extrapolated, and complete Table 2 or call it a selection | text |
| A3 | Say in the abstract that matched gain is read with the module forced open, and that stream intervals hold the six tasks fixed | text |
| A4 | Correct the shared-read-matrix sentence and report seed 137 | stored units |
| A5 | Correct Equation 1, the 16 background passages and the preservation batch | text |
| A6 | Recompute or delete 4.64 | stored curves |
| A7 | Report the slowed edit and LoReFT | text |
| A8 | Add tasks, settings and router to an appendix, with code | text |

The measurement paper is leaning reject as it stands, and leaning accept once these are done, in order of weight.

| # | Fix | Cost |
| --- | --- | --- |
| B1 | State the lead in the composite's own standard deviation and correct the units of Table 3 and of the 0.016 | stored report |
| B2 | Report "a lead of 0.20 or more is narrowly excluded" with the estimate first | text |
| B3 | Disclose or recount the relay control on the concept networks | stored genomes, or text |
| B4 | Correct the target percentages, restore the caveats and describe the released runs as they were | stored report |
| B5 | Correct the plan attribution, the random-graph values and the description of the sweeps | text |
| B6 | Add the settings in an appendix, with code | text |

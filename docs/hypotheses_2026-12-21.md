# Which hypotheses to test, 2026-12-22

This is the final plan; it replaces the interim version of 21 December. Ten experiments survive out of 27 proposals. Each has a full protocol with arms, checks, decision rule, power, code and command in [hypotheses_2026-12-21_protocols.md](hypotheses_2026-12-21_protocols.md). The original proposals are kept in [hypotheses_2026-12-21_full-designs.md](hypotheses_2026-12-21_full-designs.md).

No experiment has been run. The scripts for experiments 1, 3 and 4 are written, tested on small stand-in models and reviewed. All ten together take about 21 hours of machine time on this computer, one job at a time, and about 16 hours if the two conditional parts turn out not to be needed. Two of them need raters, one needs a download.

## Decision

Run these three first, about 7.5 hours. Each bears on one sentence in the abstract, the discussion or the limitations of one paper.

1. **Is the held-out critic any good (Paper 1, 0.6 h)?** The paper's verdict that an independent model sees about four concepts where the search's own model sees more than forty rests on a critic that was never tested on pictures bred by people. Three released pictures can show that the critic fails; they are too few to calibrate it.
2. **Does confinement protect anything at equal gain (merged draft, 4.6 h)?** This decides the draft's only positive result.
3. **Do random sparse graphs show the same gap in distinct maps (Paper 2, 2.3 h)?** This decides the only part of H4 that holds on every teacher.

The score ablation with copies barred (Paper 1, 1.3 h) needs no new code for its runs and can be started while the driver for the second experiment is written.

## What to expect

The stored results point to a loss for the merged draft and for Paper 2, and the plan should be started in that knowledge.

- **Merged draft.** The likely outcome is that the fivefold advantage of 64 atoms disappears when both edits have learned equally much (predicted ratio 0.6 to 1.5). The draft would then be a negative result throughout: what protects earlier skills is a router and separate storage.
- **Paper 2.** Random graphs will probably show the same gap, since they do in Paper 1. What remains for Paper 2 is the question of what selection adds to the language model that writes the texts, which experiment 6 answers.
- **Paper 1.** It has the most to gain. An archive of more than nine thousand networks bred by people now exists, and with 150 of them the paper's measures can be tested on the property that they are meant to detect. With the three networks used so far, a difference of one standard deviation is found with a probability of 14%.

## The ten experiments, in running order

| # | Question | Paper | Supported if | Refuted if | Hours | Needs |
|---|---|---|---|---|---|---|
| 1 | Does the held-out critic name our pictures more often than pictures nobody selected? | 1 | Difference above zero (95% interval) | Upper limit below 10 points | 0.6 | About 170 lines |
| 2 | Does the novelty score still widen the archive with copies barred? | 1 | Both intervals (DINOv2 and CLIP) exclude 1 | Upper limit of the DINOv2 ratio below 1.10 | 1.3 | Runs ready; about 100 lines of analysis |
| 3 | Does a span of 64 atoms protect the base skills at equal gain? Two further arms: a slowed unconfined edit, and LoRA behind the same router | Merged | Lower limit of the ratio above 2 | Upper limit below 2 | 4.6 | About 620 lines with tests |
| 4 | Do rewired random graphs show at least half of the evolved networks' gap in distinct maps? | 2 | Lower limit above half of the gap | Upper limit below half | 2.3 | About 290 lines |
| 5 | Do the 64 directions have to be SAE atoms? | Merged | Random span equal within a factor of 2 | Interval above 1 and estimate at least 2 | 3.2 | About 60 lines in the driver of 3 |
| 6 | What does selection add to sampling the language model? With ordinary sentences as a second reference | 2 | Lead over random parents above zero and at least 5 concepts | Upper 90% limit below 5 | 2.7, and 2.2 more on a lead of 4 | About 210 lines |
| 7 | How large is the graft's advantage over static steering that is not told the skill? | Merged | Upper limit of the ratio below 5 | Lower limit above 5 | 1.2 | About 150 lines; evaluation only |
| 8 | Do networks that people bred stand out from rewirings and from neutral growths of their own parts? | 1 | Lower limit against rewirings above zero; breeding is credited only if the lower limit against growths is above zero too | Upper limit against rewirings below 0.2 SD | 3.1 | Download; about 520 lines |
| 9 | Do the archived texts make sense? | 2 | More senseless than corpus sentences on the same concepts | Upper limit of the difference below 15 points | 0 | Three raters, 1.5 h each; texts from 6 |
| 10 | Do people agree on what the evolved pictures show? | 1 | Human-bred pictures ahead | Upper limit of the difference below 15 points | 0.1 | Five raters, 40 min each; pictures from 8 |

"Supported" and "refuted" refer to the claim as the protocol words it. In experiment 5 the claim is that random directions do as well, and in experiment 10 that evolved pictures are named less often. An interval that fits neither column is reported as undecided. In experiments 1, 2, 8, 9 and 10 a narrow interval can fit both columns, namely if an effect exists but is smaller than the claim needs. The refutation then counts, and the size of the effect is printed.

Two parts are conditional:

- **Experiment 5** runs only if experiment 3 supports the claim or leaves it undecided. Without protection at equal gain there is nothing whose source could be asked for.
- **Experiment 6** gets its two extra arms only if the full score leads random parents by at least four concepts.

## What needs your decision

1. **The first runs.** Each needs your go-ahead.
2. **The state of the code.** The switch that bars copies and the two repaired controls are uncommitted. All runs should come from one commit.
3. **Backup.** The results behind the three papers (32 GB for Paper 1, 80 MB for the others) are not under version control. They should be copied before anything new is written.
4. **The download for experiment 8.** One file, `site/human/genomes.json.gz` (16.4 MB), from the Hugging Face dataset [picbreeder-vlm/picbreeder-vlm-archive](https://huggingface.co/datasets/picbreeder-vlm/picbreeder-vlm-archive). Its license file is a placeholder: attribution, research and non-commercial use, no redistribution of the genomes, final text pending. Ask the archive's authors before publishing anything that rests on it. Without the file, a reduced version on 48 networks grown here takes 2.8 h and says nothing about people, and experiment 10 cannot be run as designed, because its human-bred pictures come from the same file.
5. **Raters** for experiments 9 and 10, and whether they require an ethics review.

## Rules for every run

- Deposit the protocol in public before the run, with its primary outcome, decision rule and correction for multiple tests.
- Use a new output folder. The default folders of several scripts hold the stored results, and `run_cyclic_forgetting.py` would overwrite them even with fewer cycles.
- Run one job at a time, alone on the machine. Stored times doubled when two jobs ran together.
- Never pair a new run with a stored one. The same settings and seeds gave up to eight concepts more or fewer in two executions of one arm of Paper 2. The one exception is experiment 1, which sets new runs with random parents against stored archives. The selector runs of Paper 1 have so far repeated bit for bit on ten seeds; one stored seed is rerun first, and if it does not return its stored spacing, the comparison by seed is not reported.
- Count the unit that varies. In the merged draft the seeds share prompts, atoms and router keys, so the tasks are the units: 18 independent groups in experiment 3, against five that carry the stored result.
- Report what the decision rule returns: a refutation if its criterion is met, also when the result is unwelcome, and "undecided" if neither criterion is met.

## Already answered from stored data

These came up during the critique and are in the papers since 22 December.

- With tasks as units, the advantage of 64 atoms after equal steps is 4.3 times, with an interval from 1.5 to 12.5 (p = 0.0625).
- The novelty score also widens the archive in CLIP space, which it does not see: 1.22 times, on 9 of 10 seeds.
- Compared with random choice of parents, our selector spaces its archive 1.32 times as widely (10 of 10 seeds), and pixel surprisal has no advantage. Copies could be selected in these runs, and networks under random choice grow to the size cap; experiment 1 repeats the random arm with copies barred.
- In the published forgetting test, the advantage over a twin does not depend measurably on whether the edited weight reaches the output by one path or by several (p = 0.62).

## Dropped

| Proposal | Reason |
|---|---|
| E7, evolved wiring against rewirings in the graft | Neither graph learns the target of the edit, so the outcome would be damage and not forgetting. Experiment 4 asks the question with networks that learn |
| L4, L7 | Answered by stored curves, or built into the design; the papers say so |
| L5, V5, X3 | Too little power: the likely result is "undecided", or a claim confirmed because the test cannot fail |
| V7 | Its margin is a third of the effect's base rate, so harmlessness would follow almost automatically |
| V2 | Rewired networks also forget less than their twins, so an advantage over a twin no longer marks what people bred |
| X1, L6 | Sound, but no claim of the papers depends on them any more |

The remaining proposals were merged: X6 into experiment 1; E3 and E6 into 3; X4 and E5 into 5; X5 into 6; X2 into 8. How each disagreement between the critics was settled is recorded at the end of the protocol file.

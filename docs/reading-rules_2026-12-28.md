# Paper 1, three search regimes with elite copies barred: how the run is read (written 28 December 2026, before it was run)

**Purpose.** In the stored run (`semantic_emergence_10seed_f64`) the fixed-goal search comes back to earlier pictures in 23.8% of its late winners, the broad search in 0.01%. Of the 2,289 returns, 1,755 are exact copies. NEAT carries two unmutated elite copies into every generation, and they can win again, so part of the returns may come from that rule and not from the goal. The question is what is left when no copy can win.

**What is run.** The three regimes with the settings of the stored run and ten seeds (preset `dev5_plus_fresh5`), with `--bar-elite-copies`: in every regime the copies stay in the population but are neither scored nor selectable, so 12 parents come from 46 candidates.

    python scripts/run_semantic_emergence.py --seed-preset dev5_plus_fresh5 --bar-elite-copies --skip-stage1 --output-dir outputs/paper1/semantic_emergence_10seed_barred

**Known when this was written.** All results of the stored run. No run with the bar had been made for these regimes. If the search were otherwise unchanged and only the exact copies fell away, 534 of 9,600 late winners (5.6%) would remain returns.

**Checks, read first.** (1) Apart from the bar, the output folder and keys added to the code since, `config` in `summary.json` equals that of the stored run. (2) In all 30 runs `elite_copy_winners_total` is 0 and `elite_copies_barred_total` is 198. If a check fails, nothing is read until the cause is found.

**Tests.** Paired differences over the ten seeds, exact two-sided sign-flip test and 95% t interval.

**Primary reading.** Late revisit rate in the common DINOv2 space (`uniform_dinov2_revisit_rate_late`), fixed goal minus broad search. The cases are taken in this order:

1. The p value is 0.05 or more, or the interval contains zero, or the fixed-goal mean is below 2.4% (a tenth of the stored rate): the paper no longer says that the fixed-goal search comes back more often or moves less. The stored difference is attributed to the elite copies.
2. The difference is positive and the fixed-goal mean is at least 11.9% (half the stored rate): the claim stands with the new values, and the caveat about copies is dropped.
3. The difference is positive and the mean lies between the two: the claim stands with the new, smaller value, and the text says that the elite copies made most of the stored rate.
4. The difference is negative with p below 0.05: the claim is withdrawn and the reverse is reported.

**Second readings.** Each is reported with its own test, and none changes the primary reading.

- Breadth, fixed goal against broad search: effective rank and nearest-neighbor entropy (KoLeo) in DINOv2 and CLIP space, over winners without repeated rows (`*_without_repeats`; a repeated row equals an earlier DINOv2 row in every entry). A statement that the fixed goal is narrower is kept for a measure only if its interval excludes zero.
- Meaning, broad against pure epistemic search: share of winners with a positive margin and number of distinct concepts with a positive margin. The stored statements are kept only if the difference has the same sign and p is below 0.05.
- The change from the stored run to this one is described and not tested: the code between them differs in more than the bar.
- Everything else in `summary.json`, the audits of internal structure included, is described only.

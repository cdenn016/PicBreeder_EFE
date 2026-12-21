# Clone-free nearest-neighbor control for Table 1, 2026-12-20

This note reports the test of hypothesis 1 of `docs/peer-review_2026-12-20.md`: that with elitism clones barred, or with k = 1, nearest-neighbor novelty matches the proposed selector on archive spacing and on revisits and keeps its lead in archive and CLIP rank. The hypothesis was too cautious on spacing. Once clones cannot win, nearest-neighbor novelty produces the more widely spaced archive on all ten seeds in every variant that was run, the two selectors cannot be told apart on revisits, and the baseline keeps its lead in archive rank and, at k = 3 and k = 15, in CLIP rank. On no measured quantity does the proposed selector show a significant advantage over clone-free nearest-neighbor novelty at the Table 1 budget.

## What was run

Seventy-one runs at the Table 1 budget (population 48, 12 winners, 200 generations, 112-pixel renders, frozen DINOv2-S/14 in bf16) on the ten Table 1 seeds, one at a time on 8 threads, for about 68 minutes of wall time. Sixty are nearest-neighbor novelty at k in {1, 3, 15} with elitism clones either eligible for selection, as in the stored runs, or barred. Ten apply the same bar to RFF-BLR so that both sides of the comparison receive identical treatment, and one repeats the stored RFF-BLR run at seed 42 as a reproduction check. The eleven RFF-BLR runs are an addition to the sixty that were approved.

The bar is an observer wrapper (`src/efe_picbreeder/observer/clone_bar.py`). It removes the two unmutated elitism clones from the batch before the wrapped observer scores it, so they do not enter the neighbor pool either, and returns a score of negative infinity for them, which `boltzmann_select` maps to zero selection probability. The clones stay in the population as unselectable slots, so a barred arm selects 12 winners from 46 candidates. No tracked file was edited and no configuration key was added, which leaves the fingerprints of the stored runs intact.

Three checks tie the new runs to the stored ones. The k = 15 clones-eligible arm reproduces the stored baseline archive bit for bit on all ten seeds, and the RFF-BLR rerun reproduces the stored archive at seed 42. The spacing recomputation agrees with the repository's `koleo_entropy` to 1.2e-13. The final-population evaluation reproduces the stored effective ranks and pairwise distances exactly on the eleven runs that have stored twins, and the stored KoLeo values to within 2e-5.

## Results

Values are means over ten seeds with the sample standard deviation. Spacing is the Table 1 statistic (mean log nearest-neighbor distance plus 1e-6 on the strided 2,048-point subsample, float64), so a difference of Δ corresponds to a ratio of e^Δ in geometric-mean nearest-neighbor distance. "Copies" counts subsample points whose nearest neighbor is an exact duplicate. Late revisits are winners of generation 10 or later whose cosine similarity to a winner at least ten generations older exceeds 0.95, summed over the ten seeds out of 22,800 late winners. CLIP rank is the effective rank of the final population of 48 images under frozen CLIP ViT-B/32, as in the stored evaluation.

| Arm | Spacing | Copies | Spacing, distinct | Median NN distance | Archive rank | Clone winners per run | Late revisits | CLIP rank |
|---|---|---|---|---|---|---|---|---|
| RFF-BLR, stored | -0.612 ± 0.033 | 16.6 | -0.503 | 0.615 | 87.9 | not logged | 4 | 18.7 ± 2.1 |
| RFF-BLR, clones barred | -0.498 ± 0.011 | 0.0 | -0.498 | 0.619 | 87.7 | 0 | 8 | 18.8 ± 2.5 |
| Exact GP, stored | -0.523 ± 0.011 | 0.0 | -0.523 | 0.601 | 83.0 | not logged | 1 | 16.8 ± 1.0 |
| RND + replay, stored | -0.573 ± 0.023 | 2.8 | -0.555 | 0.588 | 77.4 | not logged | 94 | 17.8 ± 2.0 |
| k-NN, k = 15, clones eligible (Table 1 baseline) | -2.966 ± 0.143 | 369.1 | -0.584 | 0.641 | 99.7 | 319.2 | 7 | 22.6 ± 2.3 |
| k-NN, k = 3, clones eligible | -0.817 ± 0.063 | 58.0 | -0.436 | 0.661 | 95.2 | 44.5 | 1 | 21.5 ± 2.2 |
| k-NN, k = 1, clones eligible | -0.451 ± 0.017 | 0.2 | -0.450 | 0.643 | 90.2 | 0.2 | 0 | 19.5 ± 1.8 |
| k-NN, k = 15, clones barred | -0.449 ± 0.016 | 0.0 | -0.449 | 0.656 | 94.7 | 0 | 12 | 21.9 ± 1.6 |
| k-NN, k = 3, clones barred | -0.423 ± 0.011 | 0.0 | -0.423 | 0.662 | 95.0 | 0 | 1 | 21.4 ± 1.8 |
| k-NN, k = 1, clones barred | -0.433 ± 0.012 | 0.0 | -0.433 | 0.651 | 92.8 | 0 | 0 | 20.2 ± 2.5 |

The primary family was written into the analysis script before the runs finished: three comparisons, each on spacing and on late revisits, with a Holm correction over the six tests. The test is the exact two-sided sign-flip test paired over seeds, and the interval is the paired-t 95% interval.

| Comparison (selector minus baseline) | Spacing difference | Ratio | Seeds favoring the selector | Holm p | Late-revisit difference per run | Holm p |
|---|---|---|---|---|---|---|
| RFF-BLR stored vs k-NN k = 15, clones barred | -0.162 [-0.186, -0.139] | 0.85 | 0 of 10 | 0.012 | -0.8 [-1.9, +0.3] | 0.38 |
| RFF-BLR stored vs k-NN k = 1, clones eligible | -0.160 [-0.187, -0.134] | 0.85 | 0 of 10 | 0.012 | +0.4 [+0.0, +0.8] | 0.38 |
| RFF-BLR barred vs k-NN k = 15, clones barred | -0.049 [-0.061, -0.037] | 0.95 | 0 of 10 | 0.012 | -0.4 [-1.3, +0.5] | 0.47 |

A Holm p of 0.012 is the smallest value that six tests on ten seeds can return, since the unadjusted floor of the sign-flip test is 2/1024.

The selector's archive is the more tightly packed one in all thirty seed-level spacing comparisons of the primary family. The like-for-like comparison is the third row, where neither side can select a clone: the selector's geometric-mean nearest-neighbor distance is 0.95 of the baseline's. Against the other clone-barred arms the ratio is 0.93 (k = 3) and 0.94 (k = 1), again on 0 of 10 seeds. The second row needs no wrapper at all: changing `knn_k` from 15 to 1 in the stored baseline configuration is enough, because a clone's nearest archive neighbor is its own original at distance zero, so its score is the lowest in the batch. Two clones were selected in 2,000 generations under that setting, against 3,192 under k = 15.

The same ordering holds on the quantities that no floor constant enters. The median nearest-neighbor distance is larger for every clone-free nearest-neighbor arm than for RFF-BLR (0.643 to 0.662 against 0.615 and 0.619), on at least 9 of 10 seeds in each pairing. Archive effective rank is higher for the baseline (94.7 against 87.9 at k = 15 barred, 9 of 10 seeds, unadjusted p = 0.004; 90.2 against 87.9 at k = 1 eligible, 8 of 10, p = 0.043). The exact GP, which never selected a copy in the stored runs, also trails clone-free nearest-neighbor novelty on spacing by 0.07 on 0 of 10 seeds.

On late revisits nothing is resolved. Totals run from 0 to 12 in 22,800 for every arm with exact memory, none of the three primary tests approaches significance, and the counts are too small to resolve much: the largest contrast in the family, 12 against 4, has an unadjusted p of 0.19. Two unadjusted contrasts are worth recording as leads only: k = 15 with clones barred has 12 late revisits against 0 for k = 1 barred (7 of 10 seeds, p = 0.016) and against 1 for the exact GP (7 of 10, p = 0.016). The RND ensemble with replay remains the only archive-keeping selector with a clearly higher count (94).

The baseline keeps its lead in CLIP rank at the larger neighborhood sizes: 21.9 against 18.7 for k = 15 barred (9 of 10 seeds, unadjusted p = 0.006) and 21.4 against 18.7 for k = 3 barred (9 of 10, p = 0.021). At k = 1 the difference shrinks to 0.9 and 1.6 and is not significant (p = 0.36 and 0.16). On final-population DINOv2 rank no pair of arms differs at the 0.05 level.

Barring clones changes the selector only through the copies it removes. Its 113 repeat winners over ten seeds disappear and the printed spacing rises by 0.113 on all ten seeds, while distinct-image spacing, median distance, archive rank and CLIP rank are unchanged (p between 0.39 and 0.89). The 16.6 copies per subsample in the stored RFF-BLR runs are therefore elitism clones as well.

## Why the review's deduplicated comparison pointed the other way

The review removed exact duplicate rows from the stored archives and found the selector ahead of the baseline by 0.080 among distinct images. The control reverses that sign (the selector trails by 0.054 against k = 15 barred), and the stored archives show why post hoc deduplication was not a substitute for the control. In the clones-eligible k = 15 arm there are, per run, 485 archive rows with an exact duplicate and a further 76 rows whose nearest neighbor lies at a nonzero distance of at most 0.05, under a tenth of the typical nearest-neighbor distance. Of those 756 near copies over ten seeds, 669 sit exactly one generation from their neighbor, which is the signature of a re-selected clone. Exact-row deduplication leaves them in, and each contributes a strongly negative term to the mean log distance. I did not trace why a clone's embedding sometimes differs from its original's in the low-order bits; batch-position dependence of the bf16 encoder is the likely cause and is untested. The second reason is that deduplication cannot return the lost search effort: under k = 15, clones took 13.3% of all winner slots (3,192 of 24,000), and those slots produced no new image.

## Consequences for the manuscript

The spacing comparison against nearest-neighbor novelty in Table 1 and in the abstract cannot be repaired by reporting distinct-image values. Under a protocol in which neither method can re-select an unmutated copy, the proposed selector spaces its archive 5 to 7 percent more tightly than nearest-neighbor novelty, and 15 to 17 percent more tightly when the stored selector runs are used. The statement the data support is that the mean-of-15 novelty score, combined with an undisclosed elitism of two, re-selects four in five of the clones it is offered, and that removing this interaction by either of two one-line changes makes nearest-neighbor novelty the stronger method on spacing, median distance, archive rank and CLIP rank.

This narrows what the selector half of the paper can claim. The review's "what survives" paragraph listed rare clone re-selection as a property of closed-form selectors with exact memory; the control shows it is a property of the k = 15 scoring rule, since k = 1 has the same archive and re-selects two clones in ten runs. The remaining contributions that this control does not touch are the shift penalty, whose effect on shift sensitivity was not measured here, and the representation section. A short paper presenting the selector as an improvement over novelty search on archive diversity is no longer available; the result as it stands is that an uncertainty-driven selector comes within about 5 percent of novelty search on spacing and shows no detectable advantage on any measured axis.

## Limits

The control uses one encoder, one budget and the ten development seeds of Table 1, so it inherits the review's objection that no fresh seeds were used. The bar leaves two dead slots in the population rather than replacing clones with mutated offspring; a run with elitism set to zero was not done, and the unmodified k = 1 arm is the evidence that the outcome does not depend on the wrapper. Pixel surprisal, the shift-penalty variant of the baseline, the RND arms and the objectness ablation were not rerun, so the review's remarks on those rest on post hoc deduplication, which this note shows can mislead in sign. Shift sensitivity and jitter variance were not computed for the new arms. Outside the six primary tests, the comparisons are unadjusted and number 136 (17 pairs on 8 metrics); they are reported as description. CLIP rank is computed on 48 images per run. The scripts and the wrapper are uncommitted, so the provenance sidecars record the current HEAD and do not hash these files.

## Files and reproduction

The runs are under `outputs/paper1/knn_clone_control_10seed/` (`runs/`, `run_manifest.json`, `run_log.txt`, `analysis.json`, `final_population_eval_check.json`). The code is `src/efe_picbreeder/observer/clone_bar.py`, `tests/test_clone_bar.py` (7 tests pass), `scripts/run_knn_clone_control.py`, `scripts/eval_knn_clone_control_final_population.py` and `scripts/analyze_knn_clone_control.py`. To reproduce with the interpreter that holds the editable install:

```powershell
C:/anaconda/python.exe scripts/run_knn_clone_control.py --resume --num-threads 8
C:/anaconda/python.exe scripts/run_knn_clone_control.py --resume --num-threads 8 --arms rff_blr_clones_eligible --seeds 42
C:/anaconda/python.exe scripts/run_knn_clone_control.py --resume --num-threads 8 --arms rff_blr_clones_barred
C:/anaconda/python.exe scripts/eval_knn_clone_control_final_population.py --num-threads 8
C:/anaconda/python.exe scripts/analyze_knn_clone_control.py
```

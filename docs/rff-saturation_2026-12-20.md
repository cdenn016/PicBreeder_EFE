# Random features against the exact kernel on the stored runs, 2026-12-20

This note reports the test of hypothesis 5 of `docs/peer-review_2026-12-20.md`: that the variance a posterior on $p$ random features retains follows $1 - N/p$, and that its ranking of candidates agrees poorly with the exact Gaussian process once the number of archived points $N$ exceeds $p$. The first half holds in a modified form and the second half is wrong. At the paper's $p = 1{,}024$ the random-feature posterior retains 14% of the variance the exact kernel retains after generation 84, yet its ranking of the candidates that are not clones still agrees with the exact kernel's at a Spearman correlation of 0.94. What saturation does destroy is the separation of exact copies. An elitism clone has a standardized score of -3.8 under the exact kernel throughout a run; under 1,024 features it rises from -3.6 to -0.9, and the replay predicts 9.8 clone winners per run where the stored runs have 11.3 exact repeats and the stored exact-GP runs have none. The duplicates in the selector's archive are therefore a consequence of feature saturation.

## What was run

`scripts/analyze_rff_saturation.py` replays the ten stored RFF-BLR runs from the logs of `scripts/run_lineage_logging.py`, which hold all 48 candidates of every generation with the winners flagged. In dual form the random-feature posterior is a Gaussian process whose kernel is $k_p(z, z') = \psi(z)^\top\psi(z')$,
$$\sigma^2_{\mathrm{epi}}(z) = \lambda^{-1} k_p(z, z) - \lambda^{-2} k_{p,N}(z)^\top \bigl(\lambda^{-1} K_p + \operatorname{diag}(r)\bigr)^{-1} k_{p,N}(z),$$
so one routine scores the candidates of generation $t$ under the exact multi-scale kernel and under $p \in \{256, 1{,}024, 4{,}096, 16{,}384\}$ features, conditioned on the 16 pre-seed stimuli and the winners of earlier generations ($N_t = 16 + 12t$), with the selector's prior precision and noise model. The routine agrees with both stored observers in the tests (`tests/test_rff_saturation.py`, 4 pass), and at $p = 1{,}024$ with each run's own feature seed it reproduces the epistemic variance the run logged for every candidate to $3 \times 10^{-8}$. The replay took 4 minutes on 4 threads.

The scorers are all applied to the populations that the 1,024-feature selector produced. The exact kernel and the other feature counts are scored on those candidates and did not steer the runs. Rank statistics are over the 46 candidates of a generation that are not elitism clones; the clone statistics describe the other two. The retained-variance ratio and the clone block were added after the first results had been seen.

## Results

Entries are means over ten seeds. Sample SDs are at most 0.02 for the first six quantities and at most 0.08 for the standardized clone score; the SD of the clone-winner counts is given. The three windows are generations 1 to 20 ($N \le 256$), 21 to 84 ($N \le 1{,}024$) and 85 to 199.

| Quantity | Window | Exact kernel | $p = 256$ | $p = 1{,}024$ | $p = 4{,}096$ | $p = 16{,}384$ |
|---|---|---|---|---|---|---|
| Share of prior variance retained at the candidates | 1 to 20 | 0.326 | 0.166 | 0.269 | 0.312 | 0.322 |
| | 21 to 84 | 0.294 | 0.031 | 0.119 | 0.231 | 0.277 |
| | 85 to 199 | 0.266 | 0.009 | 0.038 | 0.134 | 0.224 |
| Retained variance relative to the exact kernel | 1 to 20 | | 0.50 | 0.82 | 0.96 | 0.99 |
| | 21 to 84 | | 0.10 | 0.40 | 0.78 | 0.94 |
| | 85 to 199 | | 0.03 | 0.14 | 0.50 | 0.84 |
| $\max(0, 1 - N/p)$, window mean | 1 to 20 | | 0.45 | 0.86 | 0.97 | 0.99 |
| | 21 to 84 | | 0 | 0.37 | 0.84 | 0.96 |
| | 85 to 199 | | 0 | 0 | 0.58 | 0.90 |
| Spearman correlation with the exact-kernel score | 1 to 20 | | 0.89 | 0.97 | 0.99 | 1.00 |
| | 21 to 84 | | 0.86 | 0.95 | 0.99 | 1.00 |
| | 85 to 199 | | 0.83 | 0.94 | 0.98 | 0.99 |
| Share of the exact kernel's twelve best among the scorer's twelve best | 1 to 20 | | 0.77 | 0.88 | 0.93 | 0.97 |
| | 21 to 84 | | 0.77 | 0.86 | 0.92 | 0.96 |
| | 85 to 199 | | 0.75 | 0.86 | 0.91 | 0.96 |
| Standard deviation of the score across candidates | 1 to 20 | 0.104 | 0.098 | 0.104 | 0.104 | 0.104 |
| | 21 to 84 | 0.090 | 0.040 | 0.077 | 0.088 | 0.090 |
| | 85 to 199 | 0.089 | 0.014 | 0.045 | 0.077 | 0.087 |
| Standardized score of an elitism clone | 1 to 20 | -3.79 | -2.89 | -3.60 | -3.75 | -3.78 |
| | 21 to 84 | -3.87 | -0.64 | -2.76 | -3.65 | -3.82 |
| | 85 to 199 | -3.74 | +0.92 | -0.90 | -2.99 | -3.58 |
| Expected clone winners per run | all | 0.03 ± 0.01 | 137 ± 5 | 9.8 ± 1.2 | 0.12 ± 0.02 | 0.04 ± 0.01 |

The candidates of a run are not unrelated to its archive. Under the exact kernel they keep about 30% of the prior variance, so $1 - N/p$ cannot describe the retained share itself, and for 1,024 features the two differ by 0.17 on average. It describes the ratio to the exact kernel: the ratio follows $\max(0, 1 - N/p)$ to within 0.04 to 0.11 on average over a run, with a floor after saturation where the formula gives zero (0.14 at $p = 1{,}024$), because noisy observations do not exhaust a direction.

The ranking survives the loss of variance. With 1,024 features the score's ordering of the candidates agrees with the exact kernel's at 0.97 before saturation and 0.94 after it, and the two share 86% of their twelve best. The spread of the score halves (0.045 against 0.089), which the runner's standardization undoes. Even 256 features, saturated from generation 20, keep a correlation of 0.83.

The clones do not survive it. A clone is an exact copy of an archived winner, and under the exact kernel its score lies 3.8 standard deviations below the mean of its generation at every stage of a run, which leaves it no chance under the Boltzmann rule. Under 1,024 features the gap closes as the features saturate, to 0.9 standard deviations in the last 115 generations, and the Monte Carlo estimate of the runner's selection rule gives 9.8 ± 1.2 clone winners per run. The stored runs contain 11.3 ± 2.6 exact repeats of an earlier winner per run, and the stored exact-GP runs contain none. With 256 features the clones end above the mean. With 4,096 the expected count is 0.12 per run.

## Consequences

The manuscript describes the selector as having exact memory of its archive. That holds for the exact kernel and, at the Table 1 budget, for 4,096 or more features; at 1,024 it fails after about generation 85, and the failure has a specific signature, the re-selection of exact copies. The 16.6 copies per 2,048 archive rows in the stored runs, and with them the spacing deficit of 0.11 that `docs/knn-clone-control_2026-12-20.md` removed by barring clones, are this effect. That note traced the baseline's heavy clone re-selection to its $k = 15$ rule; the selector's own, lighter clone re-selection now has a cause as well.

On the question the hypothesis was meant to decide, whether the exact GP should be the method: for the clones it should, or the feature count should be 4,096, or the clones should be barred; any of the three removes the duplicates. For the ranking of everything else the choice matters little at this budget, since the two scorers order the non-clone candidates almost identically. The matched comparison of archives, the exact GP and the 1,024-feature selector both with clones barred, is reported in `docs/clone-free-table1_2026-12-21.md` and agrees: the exact GP's archive is spaced 1.2% more widely (9 of 10 seeds, unadjusted p = 0.014, Holm-adjusted 0.055 in a family of ten) and the two do not differ on median nearest-neighbor distance, archive rank, final-population rank or shift sensitivity.

## Limits

The replay scores candidates from runs that the 1,024-feature selector steered. A run steered by the exact kernel or by another feature count would visit other candidates, so the agreement statistics describe the scorers on a common population and say nothing about how their archives would differ; the stored exact-GP arm and the clone-free rerun address that. The clone-winner counts are Monte Carlo estimates (256 draws per generation) of the runner's rule applied to the replayed scores, and the comparison with the stored runs counts exact repeats in the winner archive, which are almost all clones. The ten seeds are the development seeds. The scripts are uncommitted, and the provenance sidecar records the current HEAD without hashing them.

## Files and reproduction

Outputs are under `outputs/paper1/rff_saturation/` (`analysis.json` with per-seed and seed-mean curves by generation, `analysis_log.txt`). The code is `scripts/analyze_rff_saturation.py` and `tests/test_rff_saturation.py`; the input is `outputs/paper1/lineage_logging_10seed/`.

```powershell
C:/anaconda/python.exe scripts/analyze_rff_saturation.py --num-threads 4
```

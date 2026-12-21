# Offspring statistics of the RFF-BLR selector and the case for an expected free energy, 2026-12-20

This note reports the four measurements proposed for hypothesis 15 of `docs/peer-review_2026-12-20.md`, which asks whether a generative model of offspring can carry an expected free energy for parent selection. The linear-Gaussian model proposed for that purpose is rejected: its predictive distribution covers 8% and 19% of held-out children where it should cover 50% and 90%. A repaired model, with an anisotropic and heavy-tailed displacement law and a drift toward the population center, is calibrated on displacement size, and under it the choice of parent is a policy with an informative though broad outcome. Shift sensitivity and CLIP utility are both inherited, with regression slopes of 0.48 and 0.47, so both can enter as expectations over offspring. The expected free energy of the repaired model is not the score the selector computes. The measurements therefore support building a selector that would earn the name, and they do not support attaching the name to the present one.

## What was run

`scripts/run_lineage_logging.py` replays the Table 1 configuration of the RFF-BLR selector (`configs/default_rff_dinov2.yaml`: population 48, 12 winners, 200 generations, 112 pixels) on the ten Table 1 seeds, with the observer wrapped in a recorder (`src/efe_picbreeder/observer/recording.py`) that keeps every individual and changes nothing. Each of the ten winner archives equals the stored archive of the same seed bit for bit, so the logged runs are the runs behind Table 1. A generation's record holds, for all 48 individuals, the genome and parent identifiers, the elitism-clone flag, the selection flag, the DINOv2 embedding, the shift variance, the selector's score with its epistemic and aleatoric parts, the node and connection counts, and the CLIP ViT-B/32 embedding with the broad objectness utility and the objectness margin of the manuscript's semantic section. The CLIP quantities are logged and play no part in selection. The stored runs could not supply these pairs, because they keep the winners only. The ten runs took 19 minutes on 8 threads and the analysis 2 minutes; the logs occupy 565 MB.

A pair is a child that is not an elitism clone together with its first parent in the preceding generation. Each run has 9,154 pairs (46 children in each of 199 generations), of which 4,593 ± 57 have one parent and 4,561 ± 57 come from crossover, and 398 clones. Embeddings are unit vectors in $d = 384$ dimensions, so the displacement $\delta = z_{\text{child}} - z_{\text{parent}}$ satisfies $\|\delta\|^2 = 2(1 - \cos)$. Statistics are computed within each run and reported as mean ± sample SD over the ten runs. Where a sign is meaningful the p-value is the exact two-sided sign-flip test against zero, whose floor at ten seeds is 0.002. Trait correlations are computed after centering the child's and the parent's values within generation, so that a trend shared by a whole population does not count as inheritance.

## The model under test

The proposal treats "parent $i$ reproduces" as a policy. The content of its child is $s = z_i + W\psi_i + \xi$ with $\xi \sim \mathcal{N}(0, \sigma_m^2 I_d)$, where $\psi_i$ is the selector's random-feature vector at the parent and the rows of $W$ have a Gaussian prior with posterior covariance $\Sigma_t$. The child is observed through $V$ shifted views, $o^{(v)} = s + \varepsilon^{(v)}$ with $\varepsilon^{(v)} \sim \mathcal{N}(0, \sigma_a^2 I_d)$. With preferences $\ln \tilde P(o) = \lambda_{\text{prag}} u(o) + \text{const}$, the one-step expected free energy is
$$G(i) = -\frac{d}{2}\ln\Bigl(1 + \frac{\psi_i^\top \Sigma_t \psi_i}{\sigma_m^2 + \sigma_a^2/V}\Bigr) - \frac{d}{2}\ln\Bigl(1 + \frac{V\sigma_m^2}{\sigma_a^2}\Bigr) - \lambda_{\text{prag}} \mathbb{E}[u(o) \mid i],$$
whose three terms are the information gained about $W$, the information gained about the child's content, and the expected utility. A one-step expected free energy with parameter uncertainty is Bayesian experimental design (Lindley, 1956) plus expected utility, and the decomposition into epistemic and pragmatic value is that of Friston et al. (2015). The four measurements test the ingredients: that offspring are localized about the parent with a spread $\sigma_m^2$ (measurement 1), that the shift sensitivity and the utility of a child can be predicted from the parent, so that $\sigma_a^2$ and $u$ may be indexed by the policy (measurements 2 and 3), and that the predictive law of $\delta$ is calibrated on children it has not seen (measurement 4). The rule stated before the run was that measurements 1 and 4 decide whether the name is defensible for the novelty-only score, and 2 and 3 whether the shift penalty and the utility belong inside the model. The algebra here and below was a hand derivation when this note was written; the expression for $G$ has since been checked against brute-force log-determinants in `tests/test_offspring_efe.py`.

## Measurement 1: offspring spread

| Quantity | Mean ± SD over ten seeds |
|---|---|
| $\sigma_m^2 = \mathbb{E}\|\delta\|^2 / d$, single-parent children | $(1.58 \pm 0.05) \times 10^{-3}$ |
| Mean $\|\delta\|^2$; mean cosine to the parent | 0.607 ± 0.020; 0.696 |
| $\|\delta\|$ at the 5th, 25th, 50th, 75th and 95th percentile | 0.44, 0.63, 0.77, 0.89, 1.05 |
| Mean squared distance to another winner of the parent's generation | 0.941 ± 0.013 |
| Mean squared distance to any other individual of that generation | 0.884 ± 0.015 |
| Children whose nearest winner is their parent (chance is 1 in 12) | 53.1% ± 2.6% |
| Mean rank of the parent among the 12 winners | 2.78 ± 0.13 |
| Regression of child embedding on parent embedding: slope; correlation | 0.344 ± 0.014; 0.334 ± 0.015 |
| Share of neutral mutations | $6 \times 10^{-5}$ |
| Distance of an elitism clone from its parent: median; 99th percentile | 0; 0.014 |
| Coefficient of variation of $\|\delta\|^2$ (an isotropic Gaussian gives 0.072) | 0.454 ± 0.012 |
| Participation ratio of the displacement second moment, of 384 | 44.5 ± 2.5 |
| Sibling intraclass correlation of $\ln\|\delta\|^2$ | 0.158 ± 0.042; 10 of 10; p = 0.002 |
| Family spread against the parent's epistemic score (Spearman) | 0.288 ± 0.024; 10 of 10; p = 0.002 |
| Family spread against the parent's log shift variance | 0.016 ± 0.028; 7 of 10; p = 0.11 |
| Family spread against the parent's node count | 0.040 ± 0.035; 8 of 10; p = 0.014 |
| View noise $\sigma_a^2$ per dimension; $V\sigma_m^2 / \sigma_a^2$ | $1.57 \times 10^{-5}$; 204 ± 27 |
| $\sigma_m^2$ in the first, middle and last third of the run ($\times 10^{-3}$) | 1.39, 1.62, 1.74 |
| Crossover children: mean squared distance to the first parent; to the midparent | 0.830; 0.597 |

A child is localized about its parent, loosely. Its mean cosine to the parent is 0.70 against 0.53 to an unrelated winner of the same generation, and the parent is the nearest of the twelve winners for 53% of children where chance gives 8%. After centering within generation a child keeps about a third of its parent's deviation from the population mean, so the choice of parent accounts for about a ninth of the variance of where the child lands. The spread is stable across seeds, with a coefficient of variation of 3%, and it rises by a quarter over a run.

No mutation is neutral under this operator set. The elitism clones are exact copies, and their distance from the parent gives the encoder's reproducibility floor; 6 in 100,000 mutated children fall inside it. The same clones show that an exact copy can embed at a nonzero distance of up to 0.014 from its original, which is consistent with the batch-position account of the near copies reported in `docs/knn-clone-control_2026-12-20.md` and gives its size.

The spread is a property of the parent only to a small degree. Siblings share 16% of the variance of the log displacement size, and the rest belongs to the individual mutation. Parents with a higher epistemic score have more widely scattered children, while the parent's shift variance does not predict the scatter. View noise is two orders of magnitude below the offspring spread.

The shape of the displacement law departs from the proposal in two ways that matter for measurement 4. Displacements occupy about 44 effective dimensions of 384, and their size varies six times more than an isotropic Gaussian allows and twice as much as a Gaussian with 44 effective dimensions would.

## Measurements 2 and 3: heritability of shift sensitivity and of utility

| Trait | Children | Correlation | Slope |
|---|---|---|---|
| Log shift variance | one parent | 0.373 ± 0.022 | 0.484 ± 0.028 |
| | all, against the midparent | 0.289 ± 0.018 | 0.442 ± 0.027 |
| Broad objectness utility | one parent | 0.445 ± 0.027 | 0.470 ± 0.024 |
| | all, against the midparent | 0.349 ± 0.025 | 0.426 ± 0.026 |
| Objectness margin | one parent | 0.388 ± 0.027 | 0.421 ± 0.028 |
| | all, against the midparent | 0.296 ± 0.018 | 0.375 ± 0.025 |
| Log node count (reference) | one parent | 0.940 ± 0.017 | 0.994 ± 0.005 |
| | all, against the midparent | 0.865 ± 0.027 | 0.992 ± 0.007 |

Every entry is positive on ten of ten seeds (p = 0.002). Both traits are inherited, with slopes near one half. The parent's value accounts for 14% of the within-generation variance of a child's log shift variance and for 20% of the variance of its utility. Shift variances are floored at $3.0 \times 10^{-6}$ before the logarithm, which is the reproducibility noise of the encoder measured on the exact copies; the first version of this table clamped at $10^{-12}$, so that the 0.3% of individuals whose two views coincide entered as outliers 21 log units below the rest, and it reported 0.284 and 0.458 for single-parent children. The node count shows what a trait inherited by construction looks like under the same statistic. Parents are winners, chosen by a score that depends on shift variance, so the correlations are subject to range restriction and the slopes are the steadier figures.

Because the slope is common to all parents, the expected utility of a child is an increasing linear function of the parent's utility, and ranking parents by their own utility is the ranking by expected offspring utility; the factor 0.47 is absorbed by $\lambda_{\text{prag}}$. The same holds for a penalty that is linear in the log shift variance, with the factor 0.48.

## Measurement 4: calibration

Each generation's non-neutral single-parent children are scored by a model fitted to earlier generations only, starting once 384 earlier pairs are available, which is about generation 18 and leaves 4,197 ± 57 scored children per run. Coverage is the share of children whose squared displacement, in the model's own metric, falls in the central 50% or 90% region of its predictive distribution.

| Predictive model for $\delta$ | Gain in log density over the isotropic model (nats per dimension) | Coverage of the central 50% | Coverage of the central 90% |
|---|---|---|---|
| Isotropic Gaussian without drift, as proposed | 0 | 7.6% ± 0.3% | 18.5% ± 0.5% |
| Isotropic Gaussian with drift on $\psi$, ridge 1 | 0.087 ± 0.005 | not computed | not computed |
| The same, ridge 10 | 0.083 ± 0.003 | not computed | not computed |
| The same, ridge 100 | 0.031 ± 0.002 | not computed | not computed |
| Anisotropic Gaussian | 0.478 ± 0.008 | 11.4% ± 0.6% | 27.0% ± 0.7% |
| Anisotropic scale mixture | 0.511 ± 0.008 | 51.5% ± 1.4% | 90.4% ± 0.7% |

Every gain is positive on ten of ten seeds (p = 0.002); per child the gains are 33, 184 and 196 nats for the drift, the anisotropic Gaussian and the mixture. The proposed law fails because displacement size varies far more than a Gaussian with one variance permits. Anisotropy brings most of the gain in density and leaves the coverage wrong, and the scale mixture corrects the coverage. The drift on the selector's features gains a sixth of what the noise shape gains, which shows that the transition parameter $W$ has content to learn. Most of that content is plausibly the regression toward the population center measured above, where the driftless model assumes a slope of one and the data give 0.34; the run does not separate that reading from a location-dependent drift.

## What the measurements decide

By the rule stated before the run, the name is not defensible on the model as proposed, since measurement 4 fails for it. Measurement 1 holds in a qualified form: offspring are localized, the spread is well defined, and it depends on the parent mildly.

A repaired model passes the size check. It takes the child's content to be $s = \bar z + h(z_i - \bar z) + W\psi_i + \tau\xi$ with $h \approx 0.34$, $\xi \sim \mathcal{N}(0, C)$ for a covariance $C$ of about 44 effective dimensions, and a scale $\tau^2$ drawn from a mixture whose family-level component carries 16% of the variance of $\ln\tau^2$. If the rows and columns of $W$ are given the matching matrix-normal prior, the information gained about $W$ from one child, conditional on its scale and neglecting view noise, is $\frac{d}{2}\ln(1 + \psi_i^\top\Sigma_t\psi_i/\tau^2)$, because $C$ cancels between the predictive and the conditional entropy. The novelty-only core of the selector, a decreasing function of how often offspring have been observed from nearby parents, therefore survives in functional form. The multiplier $d$ would be replaced by the number of directions in which the offspring spread exceeds the view noise, which these logs cannot give because view noise was recorded as one number per individual.

The expected free energy of that model differs from the selector's score in four respects. The noise scale in the information term is the offspring spread, of which view noise is half a percent, whereas the selector uses a constant plus a multiple of the parent's shift variance; the shift penalty as implemented, an inflation of that denominator, has no counterpart of comparable size. Shift sensitivity enters the model elsewhere, through the information gained about the child's content (equivalently through the ambiguity term), as an additive penalty on the expected log view noise of the child, predicted from the parent's with slope 0.48 and with a coefficient fixed by the model in place of a free weight. The posterior $\Sigma_t$ counts the parent's features once for each observed child, where the selector adds each winner's features once. And the same content-information term rewards parents whose offspring scatter widely, a quantity that varies across parents and correlates with the epistemic score, and that the selector does not compute.

Measurement 3 supports the pragmatic term without qualification of form: the expected utility of a policy is linear in the parent's utility.

Two statements follow. For the present selector, the correspondence with expected free energy is interpretive: its epistemic score has the functional form of the parameter-information term of a calibrated offspring model, and its treatment of shift sensitivity does not match that model. A selector that computed $G$ for the repaired model would be an expected-free-energy selector in the one-step sense, with every term measured here; it had not been built when this note was written. It has since been built and run on the ten seeds (`docs/efe-offspring-selector_2026-12-20.md`): with the coefficient the model fixes for the shift term it drives the population to flat images, and with the parameter-information term alone it selects slightly better than the present selector.

## Limits

The runs are the ten Table 1 seeds, which are development seeds, under one selector and one encoder; offspring statistics under another selector may differ, since the selector shapes the population the children come from. The calibration check covers displacement size and differences in log density, and says nothing about direction beyond what the density gain implies. The drift and the scale mixture were not scored jointly, and the repaired model's regression term was read off the reference block and not fitted prequentially. Crossover children enter only through the midparent regressions. The reference block (distances to other winners, the embedding regression, the coefficient of variation and the thirds) was added after the four measurements had been seen. View noise was logged as a scalar per individual, so its distribution over directions is unknown. The CLIP utility uses one unshifted view. The scripts are uncommitted, and the provenance sidecars record the current HEAD without hashing them.

## Files and reproduction

Outputs are under `outputs/paper1/lineage_logging_10seed/` (`runs/rff_blr_logged_seed<seed>/lineage_log.pt` and `run_summary.json`, `run_manifest.json`, `heritability_analysis.json`, `run_log.txt`, `analysis_log.txt`). The code is `src/efe_picbreeder/observer/recording.py`, `scripts/run_lineage_logging.py`, `scripts/analyze_lineage_heritability.py` and `tests/test_lineage_logging.py` (6 tests pass). Both encoders are read from the local cache with `HF_HUB_OFFLINE=1`.

```powershell
C:/anaconda/python.exe scripts/run_lineage_logging.py --resume --num-threads 8
C:/anaconda/python.exe scripts/analyze_lineage_heritability.py --num-threads 8
```

## References

Friston, K., Rigoli, F., Ognibene, D., Mathys, C., Fitzgerald, T. and Pezzulo, G. (2015). Active inference and epistemic value. Cognitive Neuroscience 6(4), 187-214.

Lindley, D. V. (1956). On a measure of the information provided by an experiment. Annals of Mathematical Statistics 27(4), 986-1005.

# A selector that minimizes the expected free energy of an offspring model, 2026-12-20

This note reports the selector that `docs/lineage-heritability_2026-12-20.md` left unbuilt, which is the test of hypothesis 15 of `docs/peer-review_2026-12-20.md`. Scoring parents by the full expected free energy of the calibrated offspring model does not work: on ten of ten seeds the population moves to flat images, with 79% of late winners revisiting an old winner and an archive effective rank of 20 where the comparison arms reach 88 to 95. The cause is the term for information about the child's content, which rewards parents whose offspring look the same under a shift. Keeping only the information about the offspring model's parameters gives a selector that works. It has wider archive spacing than the present selector on ten of ten seeds (nearest-neighbor distances larger by 3.6%, Holm p = 0.016), it is not distinguishable from clone-barred nearest-neighbor novelty search on spacing after correction and trails it on archive effective rank, and its model stays calibrated in the runs it controls. What works is therefore one term of the expected free energy, the one that amounts to Bayesian active learning, and the title is not rescued by it.

## The selector

The policy is "individual $i$ reproduces". The content $s$ of its child is hidden and is seen through $V = 2$ shifted views. With $z_i$ the parent's embedding, $\psi_i$ its random features (the feature map of the present selector), a drift field $W$ and a child-specific scale $\tau^2$, the model is
$$s = z_i + W\psi_i + \tau\xi, \quad \xi \sim \mathcal{N}(0, C), \qquad o^{(v)} = s + \varepsilon^{(v)}, \quad \varepsilon^{(v)} \sim \mathcal{N}(0, \sigma_{a,i}^2 I_d),$$
with the matrix-normal prior $W \sim \mathcal{MN}(0, C, \kappa^{-1} I_p)$ and $\tau^2$ drawn from a mixture of $K = 33$ equally weighted values. After the observed children, the posterior covariance of the drift field is $\Sigma_t = (\kappa I_p + \sum_n \psi_n\psi_n^\top/\tau_n^2)^{-1}$ in the feature index, and the content of a child of $i$ at scale $\tau$ has covariance $(\ell_i + \tau^2) C$ with leverage $\ell_i = \psi_i^\top\Sigma_t\psi_i$. With flat preferences the expected free energy is minus the information the views carry about the hidden variables $(W, s)$, and since the views depend on $W$ only through $s$,
$$G(i) = -\frac{1}{K}\sum_{k=1}^{K} \frac{1}{2}\sum_{j=1}^{d} \ln\Bigl(1 + \frac{V(\ell_i + \tau_k^2)\lambda_j}{\sigma_{a,i}^2}\Bigr),$$
where $\lambda_j$ are the eigenvalues of $C$. The mixture leaves out a term $I(\tau; o \mid i)$ that lies between zero and $\ln K = 3.5$ nats. The expression is the sum of two terms that the literature on active inference names separately (Schwartenbeck et al., 2019): the information about parameters, $I(W; o \mid i)$, and the information about hidden states given the parameters, $I(s; o \mid W, i)$. Every policy-dependent quantity enters through the ratio $(\ell_i + \tau_k^2)/\sigma_{a,i}^2$, the predictive variance of the child's content over the view noise expected for it.

The hyperparameters are learned in each run from the parent-child pairs seen so far and treated as known when $G$ is evaluated. $C$ is the second moment of prequential residuals, shrunk toward isotropic, divided by one plus the mean leverage of the pairs absorbed (a prequential residual has covariance $(\ell_n + \tau_n^2) C$), less the view noise the measured displacements carry. The $\tau_k^2$ are quantiles of the plug-in scales of past children, and a child's weight in $\Sigma_t$ uses its own plug-in scale. $\ln\sigma_{a,i}^2$ is the conditional mean of the child's log shift variance given the parent's, from a regression centered within generation. A pair is a child that is not an elitism clone with its first parent, so crossover children are included. The prior precision $\kappa = 1$ is the value with the best held-out density in the lineage measurements. Nothing is preseeded with trivial stimuli, which the present selector is.

Selection is the runner's Boltzmann rule with $\beta = 2$ on the standardized score $-G$, as in every comparison arm. This is a softmax $q(i) \propto \exp(-\gamma_t G(i))$ with a precision $\gamma_t = \beta/\operatorname{sd}_i G(i)$ set each generation.

Two versions were run. The full score uses the view noise predicted for each parent's child. The novelty-only score gives every policy the same view noise, which leaves the leverage as the only policy-dependent quantity, so that it ranks parents by $\ell_i$. Because the view noise is small beside the offspring spread (a ratio of 204 in the lineage measurements), $I(W; o \mid i)$ in the full model is close to $\frac{d}{2}\ln(1 + \ell_i/\tau^2)$ and depends on $\sigma_{a,i}^2$ only in directions where the offspring barely vary. The novelty-only score is therefore, to that approximation, the parameter-information term of the full model taken alone. The runs do not measure how close the two rankings are.

## Checks before the runs

The formula for $G$ agrees with brute-force log-determinants of the stacked-view covariance to ten digits, including the split into the two information terms and the two-term closed form for isotropic $C$ that the lineage note gave as a hand derivation. The leverage and the posterior-mean drift agree with brute-force Gaussian conditioning on explicit Kronecker covariances. These and five further tests are in `tests/test_offspring_efe.py` (7 pass).

Two defects were found in a 40-generation smoke run of seed 42 and fixed before the ten-seed runs. First, an image whose two views coincide has a shift variance of exactly zero, which gave it no view noise and an unbounded information gain. Shift variances are now floored at $3.0 \times 10^{-6}$, the reproducibility noise of the encoder measured on the 3,980 exact copies of the stored runs. The floor is a regularization: the Gaussian model assigns unbounded information to a noise-free observation, and no floor follows from the model itself. Second, the first version counted the drift uncertainty twice in the predictive variance, once through $\ell_i$ and once through scales estimated from residuals that already contained it; the in-run calibration check read 29% and 69% at nominal 50% and 90%. After the correction described above a 60-generation rerun read 48% and 91%, and a test with a drift field drawn from the prior covers the case.

## What was run

Both versions ran at the Table 1 budget (population 48, 12 winners, 200 generations, 112 pixels, frozen DINOv2-S/14 in bf16, two shifted views) on the ten Table 1 seeds with the elitism clones barred from selection: 20 runs in 33 minutes on 8 threads. The comparison arms are those of `docs/knn-clone-control_2026-12-20.md`, scored by the same function: the present selector with clones barred, nearest-neighbor novelty search at $k = 15$ with clones barred, and for reference the present selector as stored and nearest-neighbor novelty at $k = 1$.

The primary family is archive spacing (mean log nearest-neighbor distance on the strided 2,048 subsample) and late revisits, for each new arm against the two clone-barred arms, with a Holm correction over the eight tests; its smallest attainable adjusted p is 0.016. The four tests of the full score were fixed before any run of the selector. The four of the novelty-only score were added after the smoke run had shown the full score moving the population to the shift floor, and before any ten-seed archive was read. Tests are exact two-sided sign-flip tests with paired-t intervals.

## Results

Entries are mean ± sample SD over ten seeds; late revisits are totals over 22,800 late winners.

| Arm | Archive spacing | Copies per 2,048 | Median nearest-neighbor distance | Late revisits | Archive effective rank | Final-population CLIP rank | Final-population DINOv2 rank |
|---|---|---|---|---|---|---|---|
| Full score, clones barred | -4.60 ± 1.75 | 370 ± 378 | 0.045 ± 0.023 | 18,001 | 19.5 ± 2.6 | 13.3 ± 1.6 | 12.0 ± 1.7 |
| Novelty-only score, clones barred | -0.463 ± 0.006 | 0 | 0.640 ± 0.004 | 10 | 88.5 ± 2.5 | 19.8 ± 2.1 | 25.3 ± 1.1 |
| Present selector, clones barred | -0.498 ± 0.011 | 0 | 0.619 ± 0.007 | 8 | 87.7 ± 1.9 | 18.8 ± 2.5 | 25.2 ± 1.7 |
| Nearest-neighbor $k = 15$, clones barred | -0.449 ± 0.016 | 0 | 0.656 ± 0.009 | 12 | 94.7 ± 1.9 | 21.9 ± 1.6 | 25.7 ± 1.2 |
| Present selector as stored | -0.612 ± 0.033 | 16.6 ± 4.4 | 0.615 ± 0.006 | 4 | 87.9 ± 1.9 | 18.7 ± 2.1 | 25.4 ± 1.1 |
| Nearest-neighbor $k = 1$, clones eligible | -0.451 ± 0.017 | 0.2 ± 0.6 | 0.643 ± 0.011 | 0 | 90.2 ± 2.1 | 19.5 ± 1.8 | 25.9 ± 1.0 |

| Comparison | Metric | Difference [95% interval] | Distance ratio | Seeds on which the new arm is better | p | Holm p |
|---|---|---|---|---|---|---|
| Full − present selector | spacing | -4.11 [-5.35, -2.86] | 0.016 | 0 of 10 | 0.002 | 0.016 |
| Full − nearest-neighbor | spacing | -4.15 [-5.41, -2.90] | 0.016 | 0 of 10 | 0.002 | 0.016 |
| Full − present selector | late revisits per run | +1,799 [1,617, 1,982] | | 0 of 10 | 0.002 | 0.016 |
| Full − nearest-neighbor | late revisits per run | +1,799 [1,616, 1,982] | | 0 of 10 | 0.002 | 0.016 |
| Novelty-only − present selector | spacing | +0.036 [0.027, 0.045] | 1.036 | 10 of 10 | 0.002 | 0.016 |
| Novelty-only − nearest-neighbor | spacing | -0.013 [-0.026, -0.0004] | 0.987 | 2 of 10 | 0.041 | 0.12 |
| Novelty-only − present selector | late revisits per run | +0.2 [-1.1, 1.5] | | 2 of 10, 5 ties | 0.94 | 1.0 |
| Novelty-only − nearest-neighbor | late revisits per run | -0.2 [-1.7, 1.3] | | 5 of 10, 1 tie | 0.88 | 1.0 |

The full score fails on every seed and every measure. Its archives hold between 51 and 975 exact copies per 2,048 rows, 79% of its late winners are revisits, and its final populations have half the effective rank of the other arms in DINOv2 space.

The novelty-only score is a working selector. Against the present selector under the same clone bar its spacing is wider on every seed, by 3.6% in nearest-neighbor distance, and the two do not differ on late revisits, archive effective rank (88.5 against 87.7, p = 0.28) or the final-population ranks. Against clone-barred nearest-neighbor novelty search its spacing is narrower by 1.3%, which does not survive correction. Outside the primary family the baseline is ahead on archive effective rank (94.7 against 88.5, ten of ten seeds, p = 0.002), on median nearest-neighbor distance (p = 0.004) and on the final-population CLIP rank (21.9 against 19.8, eight of ten seeds, p = 0.008), all unadjusted. The supported ordering on diversity is nearest-neighbor novelty search first, then the novelty-only score, then the present selector, with the first gap smaller than the second on spacing and larger on effective rank.

## Why the full score collapses

| Diagnostic of the selector, mean ± SD over seeds | Full score | Novelty-only score | Present selector as stored |
|---|---|---|---|
| Rank correlation of the score with log shift variance | -0.87 ± 0.03 | +0.30 ± 0.03 | not logged |
| Rank correlation of the score with leverage | -0.55 ± 0.03 | 1 | not applicable |
| Winners' mean log shift variance less the population's | -2.17 ± 0.17 | +0.32 ± 0.04 | +0.05 ± 0.04 |
| Share of the population at the shift floor, last 50 generations | 43% ± 7% | 0.5% ± 0.2% | 0.5% ± 0.3% |
| Population mean log shift variance, last 50 generations | -9.69 ± 0.59 | -4.93 ± 0.29 | -6.02 ± 0.22 |
| Generation at which a quarter of the population is at the floor | 39 ± 25 (16 to 95) | never | never |
| Learned slope of child on parent log shift variance | 0.35 ± 0.07 | not used | not applicable |
| Standard deviation of $G$ across candidates, nats (median over generations) | 121 ± 20 | 4.9 ± 0.1 | not applicable |
| In-run coverage of the model at nominal 50% and 90% | 39% and 82% | 54% and 93% | not applicable |
| Mean node count of the final population | 28.7 ± 3.9 | 32.2 ± 4.5 | 30.3 ± 3.5 |

The full score ranks candidates almost entirely by shift variance. The standard deviation of $\ln$ shift variance within a generation is of order one, the learned slope is 0.35, and the term enters $G$ with a multiplier of $d/2 = 192$, so candidates differ by about a hundred nats on this term and by a few nats on leverage. Winners sit two log units below their population in shift variance, the population follows, and within 16 to 95 generations a quarter of it is at the floor, where the two views of an image coincide. The population grids of seed 42 at generations 60 and 199 show what those images are: single flat colors, and later flat fields with a faint gradient or ring. The selector has no way back, since the leverage correlates negatively with the score once the collapse begins.

The mechanism is the hidden-state term. A flat image is the same under a shift, the model reads coinciding views as a noise-free observation of the child's content, and a noise-free observation is the most informative one a Gaussian model allows. In outcome this resembles the dark-room concern about free-energy minimization (Friston et al., 2012), reached here through the epistemic term that is usually expected to prevent it. The floor on shift variance bounds the reward and does not remove it. A model in which blank parents had a small offspring spread would lower the reward by the logarithm of that spread and would not remove it either.

The lineage note concluded that shift sensitivity enters the model as an additive penalty with a coefficient the model fixes. This run shows that the coefficient the model fixes is far too large to be usable: it drives the population to images with nothing in them. The present selector, with its weak hand-set penalty, has a population one log unit more shift-stable than the novelty-only population; the two selectors differ in other respects as well, so this run does not attribute that difference to the penalty.

## What the novelty-only score is

It ranks parents by the leverage of their features in a regression of child displacement on parent features, which is the expected information about the offspring model's parameters. That is Bayesian experimental design in the sense of Lindley (1956) and MacKay (1992), and the term active inference calls novelty. Three properties distinguish it from the present selector's score, which has the same functional form. Its regression has an observed target, the displacement of real children, where the present selector's probe target is never observed. Its noise scale is measured, where the present selector's is a constant plus a multiple of the parent's shift variance. And its predictive distribution is checked in the run it controls: 54.5% ± 1.0% and 92.9% ± 0.5% of 8,694 children per run fall in the central 50% and 90% regions, slightly conservative.

It uses no information about shift sensitivity, and it shows: its winners are more shift-sensitive than their populations, and its late populations have a mean log shift variance 1.1 above the stored present selector's, a factor of three. That comparison is against the logged replays of the stored runs, in which clones are eligible.

## Consequences for the manuscript

Hypothesis 15 is settled against the title. A selector that scores parents by the expected free energy of a calibrated model of their offspring, with flat preferences, collapses; the part of it that selects well is the parameter-information term alone. An accurate name for what works is information-gain selection, or Bayesian active learning of an offspring model, and the manuscript can say that this is the novelty term of the expected free energy and that the hidden-state term, when included with the coefficient the model gives it, destroys the search. That statement is supported by a ten-seed experiment, which the present title is not.

The novelty-only selector is also a candidate replacement for the present one: it is derived from a model that was tested, it needs no preseed and no noise constants, and it has wider spacing under a matched clone bar. It does not change the comparative conclusion of the clone control, since nearest-neighbor novelty search remains at least as diverse on every measure and significantly more so on archive effective rank.

Two routes to a full expected free energy remain untested. One is a pragmatic preference strong enough to offset the hidden-state term, for instance the CLIP objectness utility, whose expected value for a child is linear in the parent's; its weight would be a free parameter set against a term of about a hundred nats. The other is a different observation model in which the content of an image is not read through shifted views. Neither is derived from what has been measured.

## Limits

The ten seeds are the development seeds, and the comparison arms were run earlier on the same seeds. The prior precision $\kappa$, the shift floor and the number of mixture scales were fixed from the lineage measurements on those seeds and were not varied. Both arms bar the elitism clones; the selector with clones eligible was not run. Selection used the runner's standardized Boltzmann rule, so the precision was set each generation (about 0.4 per nat for the novelty-only score and 0.02 per nat for the full score); a softmax of $-G$ with unit precision would be close to greedy and was not run. The two defects described above were fixed after a smoke run of seed 42 had been seen, and the novelty-only half of the primary family was added at that point. The identification of the novelty-only score with the parameter-information term of the full model rests on the smallness of the view noise and was not checked candidate by candidate. Each observed child's scale and the predicted view noise are plug-in values, and the hyperparameters are treated as known. The population grids were inspected for one seed. The shift-variance reference for the present selector comes from runs with clones eligible. The scripts are uncommitted, and the provenance sidecars record the current HEAD without hashing them.

## Files and reproduction

Outputs are under `outputs/paper1/efe_offspring_10seed/` (506 MB: `runs/<arm>_seed<seed>/` with `metrics.jsonl` carrying the `efe_*` diagnostics, the final checkpoint, `run_summary.json` and `final_population_eval.json`; `run_manifest.json`; `analysis.json`; `run_log.txt`; `analysis_log.txt`). The code is `src/efe_picbreeder/observer/offspring_efe.py`, `tests/test_offspring_efe.py`, `scripts/run_efe_offspring.py` and `scripts/analyze_efe_offspring.py`; the comparison arms are read from `outputs/paper1/knn_clone_control_10seed/analysis.json`.

```powershell
C:/anaconda/python.exe scripts/run_efe_offspring.py --resume --num-threads 8
C:/anaconda/python.exe scripts/eval_knn_clone_control_final_population.py --control-dir outputs/paper1/efe_offspring_10seed --num-threads 8
C:/anaconda/python.exe scripts/analyze_efe_offspring.py
```

## References

Friston, K., Rigoli, F., Ognibene, D., Mathys, C., Fitzgerald, T. and Pezzulo, G. (2015). Active inference and epistemic value. Cognitive Neuroscience 6(4), 187-214.

Friston, K., Thornton, C. and Clark, A. (2012). Free-energy minimization and the dark-room problem. Frontiers in Psychology 3, 130.

Lindley, D. V. (1956). On a measure of the information provided by an experiment. Annals of Mathematical Statistics 27(4), 986-1005.

MacKay, D. J. C. (1992). Information-based objective functions for active data selection. Neural Computation 4(4), 590-604.

Schwartenbeck, P., Passecker, J., Hauser, T. U., FitzGerald, T. H. B., Kronbichler, M. and Friston, K. J. (2019). Computational mechanisms of curiosity and goal-directed exploration. eLife 8, e41703.

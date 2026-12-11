# Pre-registration: which ingredient of Picbreeder-style search produces factored CPPN representations, 2026-12-11

Written before any run of the design below exists. Nothing here has been executed. The design will be implemented on a branch, and this file will not be edited after the first run except to append a dated deviations section.

## Question

Papers 1 and 2 attribute the factored (UFR) internal representations of evolved CPPNs to open-ended, selector-driven evolution. Three observations from the December 2026 re-run and its diagnostics point elsewhere or pull in different directions. In the Paper 2 Phase 1 re-run, Fixed-Goal evolution matched the cascading EFE arm on novel-map count, PCA symmetry energy and forgetting, so the selector made no measurable difference to factoredness. In the round-1 Paper 3 results, a random sparse mask matched the evolved adapter DAG. In the twin diagnostic of 2026-12-10 (`docs/stage2-decisions_2026-12-09.md`, addendum on the twin fit gap), gradient descent from random initialization at the evolved topology reached 14 to 29 dB on an image that evolution fits exactly, so the search process also matters. The question is which of four ingredients causes factoredness: the non-gradient optimizer, incremental topology growth, sparsity or connection-cost pressure, and an open-ended rather than fixed objective. The answer bears on whether the property can transfer to gradient-trained models at scale, because growth and connection cost have gradient-based forms and evolutionary selection does not.

## Hypotheses

H1 (growth and sparsity suffice). SGD with incremental growth and a connection-cost penalty produces representations as factored as NEAT evolution on the same target images. Prediction: in the fixed-target cells, the SGD + growth + connection-cost cell is not worse than the NEAT cell on novel-map fraction and PCA symmetry energy by more than the equivalence margins below.

H2 (the optimizer matters). NEAT is more factored than every SGD cell, including SGD + growth + connection cost, on novel-map fraction and PCA symmetry energy.

H3 (the objective does not matter). Within NEAT, the open-ended EFE objective and the fixed-target objective give the same factoredness within the equivalence margins.

H4 (fit gap predicts factoredness). Across evolved genomes, the fit gap (the best PSNR that SGD from random initialization reaches at the evolved topology, below the evolved image's exact fit) correlates with factoredness: more factored genomes are harder for SGD to reach.

H1 and H2 are mutually exclusive on the primary metrics; both can fail.

## Design

A full factorial on CPPNs rendered at 112 by 112 in HSV, the Paper 1 configuration.

| Factor | Levels |
|---|---|
| Optimizer | NEAT evolution; Adam on pixel MSE |
| Growth | incremental (start minimal, add one hidden node at a scheduled interval, NEAT add-node for evolution, net2net-style function-preserving insertion for SGD); fixed (final architecture from the start) |
| Sparsity pressure | connection cost on (L1 on weights for SGD with a fixed coefficient; edge-count term in fitness for NEAT, following Clune, Mouret and Lipson 2013); off |
| Objective | fixed target image; open-ended EFE (NEAT only, since the SGD analogue is undefined) |

Targets. Fixed-target cells use the final images of ten evolved genomes: the ten-seed heroes of the supplementary campaign (`outputs/ufr_forgetting_10seed`), chosen before any cell is run. Open-ended cells run the Paper 1 EFE selector for the same number of evaluations and take the final winner.

Matched budgets. Every NEAT cell gets the evaluation budget of the hero runs (150 generations, population 48). Every SGD cell gets a fixed number of Adam steps chosen before the run (6,000, with three restarts, the Kumar-protocol twin schedule) and the same final node count as the target genome. Growth schedules end at the target genome's hidden-node count in both optimizers.

Seeds. Ten target images; each SGD cell is run from three initializations per image, the best fit kept; each NEAT fixed-target cell from three seeds per image, the best fit kept.

## Measurements

Primary metrics, computed on the final network of each cell with the existing Paper 1 code (`run_kumar_alignment.py` primitives on the layerized network):

1. novel-map fraction (novel latent maps with |rho| at most 0.98, divided by hidden units);
2. PCA symmetry energy after orthonormal rotation.

Secondary metrics: sweep straightness and mid-sweep jitter under basis-agnostic column sweeps; held-out MSE and DINOv2 drift under the masked fine-tuning forgetting probe; final PSNR and R^2 of the fit.

Fit-quality filter. A cell's network enters the primary comparison only if it reproduces its target at R^2 at least 0.99 and PSNR at least 38 dB, the existing parity rule. The number of networks excluded per cell is reported, and a cell with more than half of its networks excluded is reported as "not comparable" rather than compared.

H4 uses every evolved genome of the ten-seed heroes, the five-seed heroes and the object genomes, with the fit gap from the `fit_gap` blocks of the supplementary campaign and factoredness from the same runs.

## Analysis

Paired by target image. For each pair of cells compared, the per-image difference of the primary metric, the exact two-sided sign-flip p-value, and the 95% paired t interval. Holm correction over the comparisons named in each hypothesis.

Equivalence margins (fixed now): 0.10 in novel-map fraction and 10% of the NEAT cell's mean in PCA symmetry energy. H1 is supported when the 90% paired t interval of (SGD + growth + cost) minus NEAT lies within the margins on both primary metrics. H2 is supported when NEAT is better than every SGD cell on both primary metrics with Holm-adjusted p at most 0.05 (attainable at n = 10, where the smallest two-sided sign-flip p is about 0.002). H3 is tested with the same equivalence rule as H1, on the NEAT open-ended versus NEAT fixed-target cells with the other factors held at NEAT's defaults. H4 is a Spearman correlation between fit gap and novel-map fraction across genomes, with a permutation p-value; the direction is predicted (larger gap, lower novel-map fraction).

The ingredient attribution is read from the factorial main effects on the primary metrics, computed by two-way within-optimizer contrasts; interactions are reported but no claim is made from an interaction that this sample cannot resolve.

## Decisions fixed now

If H1 holds, the next study is a small-transformer version: growth plus connection cost in gradient training, scored against SAE-feature alignment. If H2 holds, the transfer claim to gradient-trained LLMs is not supported by this mechanism, and the papers say so. If neither holds, both are reported as inconclusive at n = 10.

Not in scope: any change to the Paper 1 to 4 analyses already recorded; human ratings; GPU runs.

## Cost

About 10 images by roughly 10 cells by 3 restarts of runs that each take one to several minutes on 4 to 8 threads, plus the factoredness probes. Estimated 6 to 12 hours of CPU, to run after the current campaigns.

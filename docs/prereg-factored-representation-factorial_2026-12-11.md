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

## Implementation details fixed before the first run (2026-12-11)

Written with the implementation and before any run of the design, including the smoke run. The code is `src/efe_picbreeder/diagnostics/factorial_ufr.py` (cells, runners, metrics, analysis) and `scripts/run_factorial_ufr.py` (driver), with tests in `tests/test_factorial_ufr.py`; the orchestrator step is `p1x_factorial_ufr`. Every choice below is one the sections above leave open.

Targets and target topology. The target of image $s$ is the lineage winner of `gen_0149.pt` in `outputs/ufr_forgetting_10seed/runs/full_rff_blr_hsv_seed{s}` (seed 42: `outputs/hero_run`), chosen as `load_winner_from_run` in `scripts/run_ufr_forgetting.py` chooses it (highest `bald_score` among the lineage entries of the checkpoint's generation, no fallback), for the ten seeds of the `dev5_plus_fresh5` preset. The target topology is the winner's enabled subgraph: its enabled connections, the inputs and outputs, and every hidden node that an enabled connection touches. Disabled connections and hidden nodes without an enabled connection are dropped, which leaves the image unchanged. The activation function of every node is part of the topology. The target's hidden-node count is the hidden-node count of this subgraph.

Direction of the primary metrics. Lower is more factored on both: fewer novel maps per hidden unit and lower PCA symmetry energy, the convention of the Paper 1 and Paper 2 UFR tables and of H4's predicted direction. PCA symmetry energy is `pca_active_hidden_sym_energy` of `extract_layer_maps_and_pca`, and the novel-map fraction is its `novel_map_fraction` at the 0.98 threshold. "Better" in H2 means lower.

NEAT fixed target, growth on. The population of 48 starts from the Paper 1 initial genome (`create_initial_genome` with the two initial hidden nodes of `configs/rff_dinov2_hsv.yaml`, as in the hero runs) and evolves for 150 generations with the hero runs' NEAT operators and rates (the `NEATConfig` defaults: add-node 0.08, add-connection 0.15, toggle 0.05, activation mutation 0.15, crossover 0.5, elitism 2, speciation with sharing) and their selection (Boltzmann Gumbel-top-12 on within-generation z-scores, beta 2). The registered "one hidden node at a scheduled interval" is implemented for NEAT as the standard stochastic add-node mutation at the hero rate, with `max_nodes` capped at the target topology's node count, so growth ends at the target's hidden-node count at most and may end below it. Fitness is $-\mathrm{MSE}(o_g, t) - \lambda_E |E(g)|$ over the 112 by 112 HSV render, with $|E(g)|$ the enabled connections and $\lambda_E = 0$ when the cost is off. The genome with the highest fitness in any generation is the run's result.

NEAT fixed target, growth off. The population of 48 consists of the target topology with every weight drawn from $N(0, 1)$ and every bias from $N(0, 0.5^2)$ (the CPPN initialization scales), and only weights and biases mutate (add-node, add-connection, toggle and activation-mutation rates set to zero). Crossover between parents with identical topology returns that topology, and the test `test_growth_off_neat_never_changes_topology` checks that no genome of the population ever changes it. Budget, selection and kept genome are as with growth on.

NEAT seeds and the kept network. The three runs per image and NEAT cell use the evolution seeds $s + 100003 (r + 1)$, $r = 0, 1, 2$, shared by the four NEAT fixed-target cells (common random numbers). "Best fit kept" is read as the run with the lowest value of the cell's own objective, $\mathrm{MSE} + \lambda_E |E|$, which is the lowest MSE when the cost is off. The same rule applies to the SGD cells.

SGD, both growth levels. Adam on the exact sparse target topology (`DifferentiableCPPN`), weights initialized from $N(0, 1)$ and biases from $N(0, 0.5^2)$ (the `train_sgd_twin` scales), learning rate $3 \times 10^{-3}$ with cosine decay to 2% of it, gradient-norm clipping at 5 (the Kumar twin trainer's settings), 6,000 steps per initialization. The three restarts of the Kumar schedule are the three initializations per image (seeds $s + 997 r$). The Kumar trainer's early stops (a restart ends at 42 dB, later restarts are skipped once one reaches 38 dB) and its polish phase are not used, so every SGD run has exactly 6,000 steps and the step budget is identical across SGD cells. Within a run the parameters are restored to the step with the lowest objective, and the run with the lowest objective of the three is kept.

Connection-cost coefficients. SGD: $\lambda_1 = 10^{-5}$ per unit of $\sum_e |w_e|$ over the edge weights (biases are not penalized), loss $\mathrm{MSE} + \lambda_1 \sum_e |w_e|$. NEAT fixed target: $\lambda_E = 10^{-5}$ per enabled connection. The two are equal so that a unit-magnitude edge has the same price in MSE units under both optimizers. At the 50 to 60 enabled connections of the existing hero topologies the cost is about $5$ to $6 \times 10^{-4}$, the MSE of a 32 to 33 dB fit, so it trades against fit near the parity bar (MSE $1.6 \times 10^{-4}$ at 38 dB) without dominating the early fit. Open-ended: the selection score is $s_i - \lambda_{\mathrm{EFE}} |E(g_i)|$ with $\lambda_{\mathrm{EFE}} = 2 \times 10^{-3}$ BALD units per enabled connection. It was set from the seed-42 hero run's lineage and metrics (within-generation BALD standard deviations of about 0.02 to 0.08 over the run), so that a difference of 20 enabled connections moves a genome by about one within-generation standard deviation before the selector's z-scoring.

SGD growth. The run starts from the inputs, the outputs and the target's edges among them (direct input-to-output and output-to-output edges). Hidden nodes are inserted in ascending node id, which is NEAT's creation order. With $H$ hidden nodes and $S$ steps, node $k$ is inserted before step $\lfloor k S / (H + 1) \rfloor$, so the $H + 1$ stages share the budget equally and the run ends at the full target topology. An edge is active when both its endpoints are active, and inactive edges are held at zero. At insertion the new node's newly active outgoing edges are set to zero before they are unmasked, so the rendered image is unchanged at that moment (checked exactly by `test_sgd_growth_insertion_is_function_preserving`), while its incoming edges keep their random initial values. One cosine schedule spans all $S$ steps, the total equals the fixed-architecture cell's, and the lowest-objective snapshot is taken only at the full topology.

Open-ended cells and the H3 pairing. The cell without connection cost is the hero run of image $s$ itself, the Paper 1 HSV `full_rff_blr` run at 150 generations by 48 that produced the target. It is not rerun, and its winner is the target genome. The cell with connection cost reruns that configuration (as `ensure_evolved_run` builds it) with evolution seed $s$ and the cost term in the observer's score, so the lineage `bald_score` and therefore the `load_winner_from_run` choice are on the cost-adjusted score. Both pair with the fixed-target cells of image $s$ by seed index. The fit filter does not apply to the open-ended cells, which have no target; the PSNR of the cost-on winner against image $s$ is reported as a description only.

Reference cell and the tests. "The NEAT cell" of H1 and H3 and the reference of H2 is NEAT fixed target with growth on and cost off (standard NEAT, "NEAT's defaults" in the H3 sentence). H1 and H3 use the two-sided reading of the equivalence rule: the 90% paired t interval of the difference (other cell minus the NEAT cell) lies in $[-m, m]$ on both primary metrics, with $m = 0.10$ for the novel-map fraction and $m$ equal to 10% of the NEAT cell's mean PCA symmetry energy over the paired images. Their exact sign-flip and Holm-adjusted p-values are reported but are not part of the rule. H2 is one Holm family of eight comparisons (four SGD cells by two primary metrics). It is supported when every one of the eight is comparable, has a negative mean difference (NEAT minus SGD), and has a Holm-adjusted two-sided sign-flip p at most 0.05. A cell is "not comparable" when more than half of its networks fail the fit filter; no comparison involving it is made, and a hypothesis that needs it is not supported. Pairs enter a comparison only when both networks of the image pass the filter.

H4. The primary H4 correlation uses the summaries that carry both a `fit_gap` block and the novel-map fraction of the same genomes, which is the reading of "from the same runs": `outputs/kumar_alignment_10seed/summary.json` (ten-seed heroes), `outputs/kumar_alignment/summary.json` (five-seed heroes) and `outputs/phase12_object_ufr/summary.json` (object genomes). The fit gap is 100 dB (the PSNR of an exact fit under the code's MSE floor of $10^{-10}$) minus the best PSNR of the layerized SGD twin family (`layerized_sgd`), and the factoredness is the layerized EFE genome's novel-map fraction. A five-seed hero whose seed is also a ten-seed hero (same configuration and seed) is counted once, from the ten-seed summary, so under the current presets the five-seed summary adds no genome. A secondary correlation uses the exact-topology sparse twin (`sgd_twin` of `outputs/ufr_forgetting_10seed/summary.json`) against the same novel-map fractions. Spearman's $\rho$ uses average ranks. The p-value permutes the novel-map fractions, exactly when $n! \le 100{,}000$ and otherwise with 100,000 random permutations (seed 0), $p = (1 + \#\text{as extreme}) / (1 + B)$. H4 is supported when $\rho < 0$ and the one-sided p in that direction is at most 0.05; the pre-registration fixed the direction but not the level.

Factorial contrasts. Within each optimizer, over the images where all four fixed-target cells of that optimizer pass the filter, the per-image growth main effect $\tfrac12[(y_{11} - y_{01}) + (y_{10} - y_{00})]$, cost main effect $\tfrac12[(y_{11} - y_{10}) + (y_{01} - y_{00})]$ and interaction $(y_{11} - y_{01}) - (y_{10} - y_{00})$ ($y_{gc}$ at growth $g$ and cost $c$) are tested with the exact sign-flip test and a 95% t interval. The cost effect within the open-ended objective is reported the same way.

Metrics. Each kept network (one per cell and image) is layerized and measured with the `run_kumar_alignment.py` constants: 16 column sweeps of 17 steps in $[-1.5, 1.5]$ with specs seeded by $1000 + s$, masked forgetting on the right half with the warm-shift edit for 150 Adam steps at $3 \times 10^{-3}$, and frozen DINOv2-S/14 (CLS), all at 112 by 112. The secondary straightness and jitter are the means over all 16 sweeps (`mean_path_straightness`, `mean_mid_sweep_jitter`). PSNR and $R^2$ are those of the network's render against the target image.

Execution. Units of work are (cell, image, run) training runs and one metric evaluation per (cell, image), each stored as JSON with a provenance hash over its configuration and the git commit (`efe_picbreeder.provenance`); `--resume` reuses a unit only when the hash matches. The default is four worker processes with four torch threads each. `--budget-scale` multiplies generations and Adam steps (at least 2 and 20) and exists for smoke runs only; the cost-off open-ended cell always uses the full-length hero run.

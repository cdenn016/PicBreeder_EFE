# Positive control of the Section 7 proxies on human-bred Picbreeder genomes, 2026-12-20

This note reports the test of hypothesis 2 of `docs/peer-review_2026-12-20.md`: that the proxies of the representation section do not separate human-bred Picbreeder genomes from size-matched random sparse CPPNs. The hypothesis holds for four of the five proxies and holds for all five once the random graphs share the genomes' activations and weights. Novel-map fraction, on either denominator, does not distinguish the skull, the butterfly and the apple from random wiring of the same parts, and against the manuscript's own random generator the three human-bred genomes have more novel maps per unit than random graphs, the opposite of the direction the manuscript reads as the signature. Hidden symmetry energy is the one proxy that separates them from that generator, and a check added afterwards indicates that it does so because the pictures are left-right symmetric. No dense twin reached parity on any of the three genomes at the selector-table budget (17.6 dB for the skull, 22.9 to 24.3 dB for the butterfly, 7.9 to 31.1 dB for the apple, against a 38 dB rule), so the manuscript's twin comparison is inadmissible on the positive cases and is reported descriptively in its own section.

## What was run

The three genomes are the XML files released with Kumar et al. (2025), `picbreeder_genomes/{apple,butterfly,skull}.zip` at commit `67c270c` of `github.com/akarshkumar0101/fer` (Apache-2.0), 11.5 KB in total, stored under `data/external/kumar2025_fer_picbreeder_genomes/`. They were parsed as data; none of the release's code or pickled files was downloaded or executed. `src/efe_picbreeder/cppn/picbreeder_import.py` converts each graph to this repository's `Genome` under the existing Picbreeder-exact basis (`configs/picbreeder_exact_rff.yaml`: zero-centered activations, radial scale 1.4, `picbreeder_hsv` color). Two conventions had to be bridged. A Picbreeder output can feed other nodes, and the brightness node of both color genomes does; it is split into a hidden node that keeps its activation and links and an identity output that reads it with weight one. The skull has a single `ink` output, so its hue and saturation outputs are constants fed by zero-weight links. Neither change alters the image.

| Genome | Hidden nodes | Connections | Depth | Hidden activations | Layerized parameters | Largest pixel gap to the reference |
|---|---|---|---|---|---|---|
| Skull | 18 | 59 | 11 | 16 gaussian, 2 sine | 1,791 | 1.7e-5 |
| Butterfly | 28 | 109 | 16 | 26 gaussian, 1 sigmoid, 1 sine | 3,136 | 3.7e-5 |
| Apple | 77 | 265 | 33 | 34 sigmoid, 22 gaussian, 21 sine | 18,212 | 5.4e-6 |

The reference is a float64 evaluation of the XML graph written independently of the renderer; the gap is the largest absolute RGB difference at 112 pixels, and it stays below 9e-5 at 256 pixels. The three renders are the upright skull, butterfly and apple of the original paper (`outputs/paper1/picbreeder_positive_control/renders/`). The lossless layerization agrees with the sparse renderer to 3e-5 or better, and all three renders are stable under one-ulp float32 perturbations.

Each genome was audited with `audit_genome_against_twins`, the function behind the manuscript's selector and random-network tables, with the settings of `scripts/run_rconstruct_twins.py` (112 pixels, 16 column sweeps, correlation threshold 0.98). It was compared with 60 random graphs from each of two generators, 360 graphs in all, every one of which had a float32-determined render. Cell R1 is `random_sparse_dag`, the generator of the selection-versus-growth factorial, at the genome's node and connection counts: activations uniform over six types, weights from a standard normal, biases with standard deviation 0.5. Cell R2 uses the same wiring procedure but keeps the genome's own multiset of hidden activations, its output activations, its multiset of weights and its zero biases, so that a Picbreeder genome and its R2 graphs differ in wiring alone. The level stage took 59 minutes on 8 threads.

## Statistics

For each genome, cell and proxy, the genome's value is placed in the distribution of its 60 matched random graphs, giving a percentile and the two-sided Monte Carlo p-value of the null that the genome is one more draw from the cell (floor 2/61). The three genomes have independent null samples, and their p-values are combined by Fisher's method. The primary family is the five proxies named in the hypothesis: novel maps per structural hidden unit, novel maps per live hidden unit, hidden symmetry energy in the PCA basis over live units, column-sweep straightness and mid-sweep jitter, each tested against each cell with a Holm correction over the five. The smallest attainable Holm p is 0.011. The family was written into `scripts/analyze_picbreeder_positive_control.py` before any unit of the run was read. I had by then seen each genome's values and three random draws per genome while timing the audit, so the family was taken verbatim from the hypothesis text and from the rows of the manuscript's tables.

## Levels against the manuscript's generator (R1)

Each cell gives the genome's value, then the mean and standard deviation of its 60 random graphs, then the genome's percentile in that distribution.

| Proxy (signature direction) | Skull | Butterfly | Apple | Fisher p | Holm p | Genomes on the signature side |
|---|---|---|---|---|---|---|
| Novel maps per structural unit (lower) | 0.778; 0.569 ± 0.145; 94th | 0.929; 0.663 ± 0.096; 100th | 0.714; 0.536 ± 0.108; 94th | 0.037 | 0.11 | 0 of 3 |
| Novel maps per live unit (lower) | 0.778; 0.608 ± 0.138; 89th | 0.929; 0.687 ± 0.094; 100th | 0.714; 0.577 ± 0.102; 92nd | 0.051 | 0.11 | 0 of 3 |
| PCA symmetry energy (lower) | 0.025; 1.225 ± 0.593; 5th | 0.093; 1.243 ± 0.526; 2nd | 0.280; 1.209 ± 0.381; 0th | 0.012 | 0.048 | 3 of 3 |
| Sweep straightness (higher) | 0.129; 0.233 ± 0.040; 0th | 0.190; 0.229 ± 0.040; 17th | 0.228; 0.243 ± 0.042; 37th | 0.15 | 0.15 | 0 of 3 |
| Mid-sweep jitter (lower) | 0.0110; 0.0029 ± 0.0015; 100th | 0.0203; 0.0045 ± 0.0038; 98th | 0.0093; 0.0040 ± 0.0025; 98th | 0.007 | 0.035 | 0 of 3 |

Two proxies separate the human-bred genomes from the generator after correction, and they point in opposite directions. Symmetry energy is far lower in the Picbreeder genomes, as the signature requires. Sweep jitter is two to five times higher, against it. The two novel-map fractions sit at or above the 89th percentile for every genome, which means that random graphs from the manuscript's generator reuse more of their maps than the skull, the butterfly or the apple does; the combined test does not survive correction (Holm p = 0.11), so the supported statement is that the proxy shows no sign of the signature in any of the three, and a lean the other way.

## Levels against wiring-only randomization (R2)

| Proxy (signature direction) | Skull | Butterfly | Apple | Fisher p | Holm p | Genomes on the signature side |
|---|---|---|---|---|---|---|
| Novel maps per structural unit (lower) | 0.778; 0.805 ± 0.105; 36th | 0.929; 0.847 ± 0.098; 81st | 0.714; 0.704 ± 0.068; 59th | 0.98 | 1.0 | 1 of 3 |
| Novel maps per live unit (lower) | 0.778; 0.885 ± 0.095; 12th | 0.929; 0.918 ± 0.067; 51st | 0.714; 0.743 ± 0.056; 37th | 0.82 | 1.0 | 2 of 3 |
| PCA symmetry energy (lower) | 0.025; 0.875 ± 0.587; 12th | 0.093; 1.025 ± 0.504; 3rd | 0.280; 1.144 ± 0.451; 5th | 0.077 | 0.39 | 3 of 3 |
| Sweep straightness (higher) | 0.129; 0.134 ± 0.027; 48th | 0.190; 0.159 ± 0.024; 88th | 0.228; 0.177 ± 0.032; 92nd | 0.43 | 1.0 | 2 of 3 |
| Mid-sweep jitter (lower) | 0.0110; 0.0325 ± 0.0182; 10th | 0.0203; 0.0289 ± 0.0163; 35th | 0.0093; 0.0273 ± 0.0159; 3rd | 0.22 | 0.89 | 3 of 3 |

When the random graphs are built from the genome's own activations and weights, nothing separates. The novel-map fractions of the three human-bred genomes fall in the middle of what random rewiring of their parts produces (Fisher p = 0.98 and 0.82). Symmetry energy keeps a consistent lean, with all three genomes at or below the 12th percentile, and the one-sided combination in the signature direction has an unadjusted p of 0.017; it was not in the primary family and the two-sided test does not survive correction.

## What the proxies respond to

The two random cells differ from each other more than either differs from the Picbreeder genomes on four of the five proxies. Moving from R1 to R2 raises the novel-map fraction by about 1.9 pooled standard deviations for each genome (0.57 to 0.80, 0.66 to 0.85, 0.54 to 0.70), multiplies jitter by six to eleven, and lowers straightness by a quarter to two fifths. The cells share the wiring procedure and differ in activation mix, weight scale and bias, so these proxies are set largely by those marginals. The run changes the three together and does not say which one matters; that is hypothesis 7 of the review.

## Symmetry energy and the symmetry of the picture

Hidden symmetry energy is low in any network that draws a left-right symmetric picture through symmetric intermediate maps, so I computed the symmetry energy of each genome's output image after seeing the level results. This block is descriptive. Across the random graphs of a cell, output and hidden symmetry energy are positively rank-correlated (Spearman 0.39 to 0.68). The apple and the butterfly are more symmetric than almost every random picture (output energy 0.053 and 0.304, at the 2nd and the 8th to 10th percentile), and the skull is moderately so (0.569, 23rd to 30th percentile, its background being asymmetric). Among the random graphs whose output is about as symmetric as the genome's (within a factor of two), the skull's hidden energy of 0.025 ranks 4th lowest of 26 in R1 and 7th of 22 in R2, and the butterfly's ranks 2nd of 11 and 2nd of 8. Only three random graphs have an output as symmetric as the apple's, and their hidden energies (0.76, 0.94, 1.09) are above the apple's 0.28. Conditional on drawing a comparably symmetric picture, then, the skull and the butterfly are not distinguishable from random graphs on hidden symmetry energy, and the apple cannot be judged. The separation in the R1 table is mostly the fact that people bred symmetric pictures.

## Twins

No twin reproduces its picture, so the twin comparison is inadmissible for all three genomes under the manuscript's parity rule ($R^2 \ge 0.99$ and PSNR $\ge 38$ dB). Each genome was given three dense twins of its layerized architecture under the selector-table protocol that `scripts/run_rconstruct_twins.py` also uses: 6,000 Adam steps at learning rate 3e-3 and up to three restarts toward 40 dB. The stage took 138 minutes on 8 threads.

| Genome | Weight layers | Trained hidden units in a twin | Twin PSNR (dB) | Twin $R^2$ | Twins at parity |
|---|---|---|---|---|---|
| Skull | 11 | 124 | 17.6, 17.6, 17.7 | 0.811, 0.811, 0.815 | 0 of 3 |
| Butterfly | 16 | 203 | 22.9, 24.3, 24.0 | 0.929, 0.949, 0.945 | 0 of 3 |
| Apple | 33 | 740 | 7.9, 31.1, 13.6 | -0.180, 0.994, 0.682 | 0 of 3 |

The misses are large. The skull's three twins stop at the same 17.6 dB, the butterfly's between 22.9 and 24.3 dB, and the apple's range from a network that fits worse than a constant image to one at 31.1 dB that passes the $R^2$ bar and misses the PSNR bar. The manuscript reports that the worst twins of its ten hero genomes stop between 27 and 35 dB after 10,000 steps; the skull and butterfly twins end below that range, on a budget of 6,000. Kumar et al. report gradient-trained networks that do reproduce these pictures, so the failure describes this budget and optimizer. No longer schedule was tried here, and why the twins stall was not investigated.

The manuscript also prints rows over all genomes, including those whose twins do not draw the picture, and the same reading is given here as description. Each cell is the genome's value followed by the mean of its three twins.

| Quantity (signature direction) | Skull | Butterfly | Apple |
|---|---|---|---|
| Novel maps (lower) | 14; 123.3 | 26; 197.0 | 55; 612.7 |
| Novel maps per live unit (lower) | 0.778; 0.995 | 0.929; 0.970 | 0.714; 0.828 |
| PCA symmetry energy (lower) | 0.025; 1.640 | 0.093; 1.534 | 0.280; 1.384 |
| Raw symmetry energy (lower) | 0.025; 1.321 | 0.095; 1.136 | 0.252; 1.191 |
| Sweep straightness (higher) | 0.129; 0.157 | 0.190; 0.196 | 0.228; 0.316 |
| Mid-sweep jitter (lower) | 0.0110; 0.0099 | 0.0203; 0.0167 | 0.0093; 0.0073 |
| Minimum identity retention (higher) | 0.815; 0.808 | 0.659; 0.798 | 0.756; 0.877 |
| Held-out error after masked fine-tuning (lower) | 0.130; 0.105 | 0.060; 0.074 | 0.336; 0.179 |
| DINOv2 drift after masked fine-tuning (lower) | 0.433; 0.156 | 0.376; 0.223 | 0.765; 0.495 |

The novel-map count reproduces the contrast of the manuscript's twin table (9.3 against 99.5 there; 14, 26 and 55 against 123, 197 and 613 here), and the contrast is the size of the dense network. A twin has 124, 203 or 740 trained hidden units where the genome has 18, 28 or 77 structural units, ratios of 0.145, 0.138 and 0.104, and the novel-map counts stand in ratios of 0.114, 0.132 and 0.090. Per unit the gap narrows to 0.78 against 0.99 for the skull, 0.93 against 0.97 for the butterfly and 0.71 against 0.83 for the apple. The apple twin with the lowest fraction (0.55) is the one that failed outright, so a low fraction is also what a collapsed network produces.

Symmetry energy is far lower in the genomes than in their twins on either basis, which is expected of twins that do not draw a symmetric picture. The one twin near parity, the apple's at 31.1 dB, has a raw-basis energy of 0.299 against the apple's 0.252 and a PCA-basis energy of 0.930 against 0.280. A single twin cannot settle whether the gap closes with the fit, but the raw-basis value agrees with the reading of the previous section, that this proxy follows the symmetry of the picture.

The sweep and fine-tuning quantities do not favor the human-bred genomes. Straightness is below the twin mean for all three genomes and jitter is above it for all three. Minimum identity retention is equal for the skull and lower for the butterfly and the apple. DINOv2 drift after masked fine-tuning is higher in the genome than in every one of its twins, nine of nine, and held-out error is above the twin mean for the skull and the apple. A twin that draws a blurred picture has less detail to lose, so these comparisons carry the same inadmissibility.

The twin stage therefore supports two statements. The manuscript's twin protocol does not reach parity on any of the three pictures in which the phenomenon was described, so the twin comparison has not been run on a positive case under its own admissibility rule. Where the twins can be compared descriptively, the contrasts that point in the signature direction are the ones already traced to network size and picture symmetry, and the functional quantities lean the other way.

## Repetition of the forgetting probe at a lower learning rate (rule fixed on 2026-12-24, before the run)

At the learning rate of the stored run the fine-tuning diverged on the three human-bred networks, so their forgetting could not be read. The repetition (`configs/reruns/picbreeder_positive_control_lr1e-4.yaml`) trains at 1e-4 and stores the errors inside and outside the mask at every step. A fixed number of steps still leaves the networks with different shares of the edit, and held-out error is therefore read where the error inside the mask has fallen to 0.75 of its start, by the rule of Amendment 4 in `prereg-selection-vs-growth-factorial_2026-12-15.md`. The random graphs that never reach this share are counted beside each percentile. All forgetting metrics are secondary here, as before, and with three networks they describe these networks only.

The twin stage is repeated for the live-unit fractions and for a description of the twins' forgetting. The twins are trained as in the stored run and are expected to miss the fit rule again, in which case no comparison of a network with its twins is admissible. Their weights are now stored, so that a further reading needs no training.

The two sweep proxies of the primary family stay means over all sixteen sweeps, as in the stored run. A sweep that moves nothing enters them with a value of about zero, however, and networks differ in how many of their sweeps do so. The means over the sweeps that move the picture, and their number, are therefore printed beside them as descriptive values.

## Consequences for the manuscript

The proxies of Section 7 do not identify the networks in which the unified factored representation was described. Novel-map fraction and the sweep metrics place the skull, the butterfly and the apple inside the range of random rewirings of their own parts, and against the manuscript's generator they place them on the side the manuscript calls less factored. The sentence that a random sparse graph with mixed activations already reaches the levels measured on evolved genomes can therefore be strengthened and redirected: such a graph reaches levels the human-bred genomes do not, which shows that the levels are not the phenomenon. The manuscript already concedes that the novel-map count measures non-redundancy of activation maps and not factoring; this control is direct evidence for that concession and against using the count, in either direction, as evidence about the phenomenon.

Section 7 therefore cannot support its closing inference that the signature is a property of sparse graphs and not of open-ended selection, because what it calls the signature is a pair of proxy levels that human-bred genomes do not share. What the section can report is narrower and still new: these proxies, including the twin comparison built on them, are determined by sparsity, activation mix and weight scale, and they fail a positive control on the three released Picbreeder genomes. The twin comparison in particular has no admissible positive case, since none of the nine twins trained here draws its picture, and its novel-map contrast is matched by the ratio of trained to structural hidden units. On symmetry energy, the one proxy with any separation, the manuscript's evolved genomes (1.16 in the PCA basis) sit with random graphs (1.08 in the manuscript, 1.2 here) and far from the human-bred ones (0.03 to 0.28). That comparison crosses rendering bases and mostly restates that the selector's pictures are not symmetric, so it should not be read as a finding about representation.

A test of the phenomenon needs a measure that passes this control first. The three genomes are now importable without loss, so a functional measure such as attribute-monotone weight sweeps (hypothesis 13) can be validated on them before it is applied to anything evolved here.

## Limits

Three genomes are all the release contains, and a combined test over three has little resolution beyond consistent, extreme deviations. The manuscript's evolved genomes were not rerun in the Picbreeder basis, so the comparisons of their levels with the values here are indicative. The R1 graphs matched to the skull have three live outputs and are colored, whereas the skull is grayscale; R2 preserves grayscale. The brightness node of the two color genomes is counted as a hidden unit because it feeds other nodes, while hue and saturation outputs are excluded from hidden diagnostics as output nodes are elsewhere in the repository. The sweep metrics use one seed for the sweep positions and DINOv2 at 112 pixels. The output-symmetry block was added after the level results were seen. Twins of the matched random graphs were not trained, so the difference between a Picbreeder genome's gap to its twins and a matched random graph's gap is not measured here. The twins were given the selector-table budget only; whether 10,000 steps (the hero-twin budget) or a longer schedule reaches parity on these pictures is not known, and until one does the twin comparison on the positive cases stays descriptive. The scripts are uncommitted, and the provenance sidecars record the current HEAD without hashing them.

## Files and reproduction

Outputs are under `outputs/paper1/picbreeder_positive_control/` (`units/<genome>/` with one JSON per audited graph including the graph itself and `picbreeder_twins.json` for the twin stage, `renders/`, `import_report_levels.json`, `analysis.json`, `run_log.txt`). The code is `src/efe_picbreeder/cppn/picbreeder_import.py`, `tests/test_picbreeder_import.py` (6 tests pass, all on hand-built genomes), `scripts/run_picbreeder_positive_control.py` and `scripts/analyze_picbreeder_positive_control.py`. Because the genome archives are downloaded data, the scripts are run in the interpreter's isolated mode:

```powershell
C:/anaconda/python.exe -I scripts/run_picbreeder_positive_control.py --stage levels --num-random 60 --resume --num-threads 8
C:/anaconda/python.exe -I scripts/run_picbreeder_positive_control.py --stage twins --resume --num-threads 8
C:/anaconda/python.exe -I scripts/analyze_picbreeder_positive_control.py
```

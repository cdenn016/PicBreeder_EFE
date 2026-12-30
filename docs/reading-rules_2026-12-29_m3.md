# Run M3 of the measurement study: how it is read (written 29 December 2026, before it was run)

The author approved the run on 29 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Question.** The two studies count distinct activation maps in different ways. The image study counts maps among the units of a graph at a variance threshold of $10^{-4}$ or $10^{-3}$, and the concept study registered the share over every slot of the layered form, copies included. M3 asks what the counts are for both sets of networks, and for their dense twins, under one counting rule with one threshold.

## The primary rule

A hidden unit's map $h$ is its activation over the whole domain, the pixel grid for an image network and the corpus points for a concept network. The unit is live if $\mathrm{std}(h) > 10^{-3}$. Its map is distinct if it is live and $|\rho(h, m)| \le 0.98$ for every input map and every distinct map $m$ counted before it, in layer order. The share of a graph is

$$ s = \frac{\text{distinct maps}}{\text{live units of the graph's own}}, $$

where the graph's own units leave out the slots that only carry a value to a later layer. Every slot of a dense twin is its own unit. A graph without a live unit of its own has no share; it is left out and counted. The code is `src/efe_picbreeder/diagnostics/one_count_rule.py`, rule `own_live_1e-3`.

The threshold $10^{-3}$ is the one both code bases already use to call a unit live. The denominator leaves out dead units, which are not reused features and of which ReLU twins have many, and copies, which come from writing a sparse graph in layers. The rule was chosen knowing what several neighboring rules give on stored data, listed below, so the choice is not blind.

## Known when this was written

Images, under this very rule (`outputs/paper1/twin_fit_2026_12_24/summary.json`): the ten hero networks have a mean share of 0.712 and their SGD twins 0.897, a gap of 0.185 [0.118, 0.253], positive in nine of ten. Four of the ten SGD twins reach $R^2 \ge 0.99$ and 38 dB, and their mean gap is 0.239. The image reading below therefore repeats a known value and is not a new test.

Concept networks, under the two stored rules (`TRACK1_RANDOM_GRAPHS_REPORT.md`): over every slot, networks 0.216, the gap to the SGD twin 0.708 evolved and 0.657 rewired, and $D = +0.303$ [0.275, 0.331], which protocol 4 registered as supported. Over the graph's own units at $10^{-4}$, networks 0.703, the gap 0.221 evolved and 0.120 rewired, and $D = +0.009$ [-0.043, 0.061]. Nothing is known about the concept twins at a threshold of $10^{-3}$.

Human-bred networks against their own graphs, under this rule (`outputs/paper1/live_unit_recount/rows.json`): networks 0.753, rewirings 0.823, growths 0.803, random sparse graphs 0.605.

While the script was tried, before this file was written, heroes 42 and 137 and one Track 1 unit (primary teacher, seed 42) were counted. Every recount returned its stored value. The unit's concept shares under the primary rule were not looked at.

## What is run

Nothing is searched. In the folder of the repository, on the workstation and alone on the machine:

    C:/anaconda/python.exe scripts/run_one_count_rule.py --num-threads 6

Run from a second working tree, the command also takes `--root` with the folder that holds the stored results. The output goes to the new folder `outputs/paper1/m3_one_count_rule`. A run that stopped is continued with `--resume`. Six threads are needed because the concept twins of the stored run were trained on six. Expected time about 1 hour, nearly all of it the training of the concept twins.

The sets are: the ten heroes with their stored SGD, ReLU and two wider ReLU twins; the 150 human-bred networks with their rewirings, growths and random sparse graphs; the three released networks with their rewirings and random graphs; the Track 1 networks of the twin stage with one rewiring each (20 seeds, two elites, both language-model teachers and the torus teacher), with SGD and ReLU twins trained again from the stored seeds; and the Track 1 networks of 100 seeds with their 20 rewirings and 20 graphs of redrawn weights.

## Checks, read first

1. Every recount of a stored graph or twin returns the values of the rules its study recorded. These are `own_all_1e-4` and `own_live_1e-3` for the image sets, and `slots_all_1e-4` and `own_all_1e-4` for the concept networks. The released and human-bred networks are held to the live share of the recount where that file has it. A set whose check fails is not read.
2. At least 95% of the concept twins trained again return the stored share under `slots_all_1e-4`. If fewer do, the twins are not those of protocol 4, and neither concept reading against twins is made. The number that differ is printed in either case.

## Tests

The unit is the seed for the heroes and the concept networks. For a concept seed, a gap $g = s_{\mathrm{twin}} - s_{\mathrm{network}}$ is averaged over its two elites and then over the two language-model teachers. A seed needs both teachers. Each mean comes with its 95% t interval and the two-sided sign-flip test.

## Primary readings

**Each of the two sets against its SGD twins**, under the primary rule and in this order:

1. A check of the set fails: it is not read.
2. The lower 95% limit of the gap is not above zero: the paper does not say that these networks have fewer distinct maps than their dense twins.
3. The mean gap over the twins that reach $R^2 \ge 0.99$ and 38 dB is zero or below, or no twin reaches them: the gap is stated as one that depends on the fit of the twins.
4. Otherwise the paper says that these networks have fewer distinct maps per live unit than their dense twins, with both shares.

A ratio is printed only as the ratio of these two shares, named as such.

**Rewirings, concept networks only.** With the gaps of the networks that have a rewiring,

$$ D = g_{\mathrm{rewired}} - \tfrac{1}{2}\, g_{\mathrm{evolved}}, $$

by seed. The claim is that the rewired graphs show at least half of the evolved networks' gap. It is refuted if the upper 95% limit lies below zero, supported if the lower limit lies above zero, and undecided otherwise. The share $g_{\mathrm{rewired}} / g_{\mathrm{evolved}}$ is printed. This reading does not replace the registered outcome of protocol 4, which stays as recorded under its own rule.

## Second readings, described

The same table under every rule of the script: thresholds $10^{-4}$ and $10^{-3}$, each with the denominators of live own units, all own units, all slots, live slots, and live own units without the relays (identity units with one input). The ReLU twins and the two wider ReLU twins. The twins that meet the fit rule only, with the number excluded. Each teacher alone and the torus teacher. Networks against their own graphs without twins: the human-bred and released networks against rewirings, growths and random graphs, and the concept networks against their 20 rewirings and 20 redrawn graphs over 100 seeds. The twins of the selector control and of the random sparse graphs were not saved; their stored shares are printed under `own_all_1e-4` and under no other rule.

## Change after the outcome (30 December 2026)

This section was written after the run and after its outcome was known. It is marked "after the outcome", and so is every reading that rests on it.

**The registered result.** The run was made at commit `47dc8e0`. Check 1 failed for the concept networks, in the twin set and in the set with 20 rewirings and 20 redrawn graphs. By the rule above, neither concept set is read: the concept networks against their twins and the rewiring reading are "not read". This stays the registered result of M3.

**Cause.** The failing rows are graphs without a hidden unit: 2 networks of the twin set and 42 graphs of the other set. Their 4 retrained twins differed in the same way, within the 5% that check 2 allows. Such a graph has no slot and so no share. The concept study had stored 0 for it, computed as distinct maps over $\max(1, \text{slots})$, and the script writes no share. Every other recount returned its stored value.

**Change.** With `--empty-graphs-return-zero` the two checks count a stored 0 on a graph without a hidden unit as returned. Nothing else passes that did not pass before. No count changes and nothing is counted or trained again: the analysis reads the stored rows of the run and writes into the new folder `outputs/paper1/m3_one_count_rule_after_outcome`, with its own provenance. The report also prints how many graphs have no share under the primary rule and are left out of the means, as the primary rule requires. Without the option the checks are those of the registered run.

From a checkout that has this change, with `$root` the folder that holds the stored results:

    $old = "$root\outputs\paper1\m3_one_count_rule"
    $new = "$root\outputs\paper1\m3_one_count_rule_after_outcome"
    New-Item -ItemType Directory $new
    Copy-Item "$old\rows_*.json" $new
    C:/anaconda/python.exe scripts/run_one_count_rule.py --root $root --stage analyze --empty-graphs-return-zero --output-dir outputs/paper1/m3_one_count_rule_after_outcome

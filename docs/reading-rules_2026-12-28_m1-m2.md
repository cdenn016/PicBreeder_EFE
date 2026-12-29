# Runs M1 and M2 of the measurement study: how they are read (written 28 December 2026, before either was run)

Neither run is authorized or written yet. A change to a rule before its run is dated here; after its run it is marked "after the outcome".

Both runs use the composite of `run_human_bred_control.py` (protocol 8 of `docs/hypotheses_2026-12-21_protocols.md`): the mean of four standardized components (the mean of the two novel-map shares, hidden symmetry energy, sweep straightness, sweep jitter), each signed toward reuse, for a network minus the mean of its own null draws, in units of the pooled standard deviation within those draws.

**Known when this was written.** All results of protocol 8. In 150 bred networks the composite lies 0.25 standard deviations [0.15, 0.35] above their own rewirings and 0.52 above their own neutral growths, with a standard deviation of 0.64 between networks. No network from a search without people has been compared with rewirings or growths of its own parts, and no null that keeps node degrees has been applied to any network.

## M1: do networks from searches without people lead their own rewirings?

**What is run.** 50 searches with the selector of Paper 1 and the elite copies barred (arm `rff_blr_clones_barred` of `run_knn_clone_control.py`, 200 generations, 48 offspring, 12 parents, 112 px), seeds 30001 to 30050, none used before, into a new folder `outputs/paper1/m1_selector_searches`. From each search one network is drawn uniformly, with the search's seed, among the winners of generations 151 to 200 that have 10 to 40 hidden nodes; a search without one is left out and counted. Each network gets three rewirings and three neutral growths drawn as in protocol 8, and all are audited as there. Expected time about 3 hours, one job at a time.

**Checks, read first.** (1) Every rewiring and growth has the nodes, activations, biases and weights of its network. (2) The first rewiring, scored against the other two, has a mean whose 95% interval contains zero. (3) At least 45 networks have complete audits. If check 1 or 2 fails, nothing is read until the cause is found. If check 3 fails, the outcome is undecided.

**Tests.** The unit is the search. 95% t interval and sign-flip test of the mean composite.

**Primary reading**, the composite over own rewirings, in this order:

1. The upper 95% limit lies below +0.20: the claim that these networks lead their own rewirings is refuted.
2. The lower limit lies above zero: it is supported.
3. Otherwise it is undecided.

A supported lead is written as a lead over rewirings. It is written as something that selection put there only if the lower limit over own growths also lies above zero; otherwise it is written as a lead that growth also shows.

**Second readings**, described: the composite over own growths; each proxy alone with Holm correction over five; the composite without the symmetry energy; and the difference between the mean of these networks and the stored mean of the 150 bred ones, with a Welch interval. No statement of equality is made from that difference.

**Power.** With the spread of the bred networks, 50 networks detect a lead of 0.25 with a probability of about 78%.

## M2: do bred networks lead a null that keeps every node's degree?

**What is run.** The 150 networks of `outputs/paper1/human_bred_control/sample.json` and the three released networks. Each gets three rewirings by double edge swaps that keep every node's in- and out-degree and every node on a path from an input to an output (`_edge_swap_wiring`, ten attempted swaps per link), with activations, weights and shuffled biases as in the stored rewirings. Each is audited as in protocol 8. A network in which no swap is possible is left out and counted. No training and no search. Expected time about 1.5 hours, extrapolated from protocol 8.

**Checks, read first.** (1) Every rewiring has the parts and the degrees of its network. (2) The stored proxies of the released networks are returned unchanged. (3) At least 120 of the 150 networks admit a swap. If check 1 or 2 fails, nothing is read until the cause is found. If check 3 fails, the outcome is undecided.

**Tests.** As in protocol 8, the unit being the founding root.

**Primary reading**, the composite over the degree-preserving rewirings, in this order:

1. The upper 95% limit lies below +0.20: the claim that bred networks lead a degree-preserving null is refuted.
2. The lower limit lies above zero: it is supported.
3. Otherwise it is undecided.

**Second readings**, described: the paired difference between this lead and the stored lead over the unrestricted rewirings; each proxy alone; the three released networks one by one; the number of swaps accepted per link.

## Added on 29 December 2026, with the code and before either run

The author approved both runs on 29 December 2026. The scripts are `scripts/run_searched_network_control.py` (M1) and `scripts/run_degree_preserving_control.py` (M2). Writing them settled the following points, which the rule above had left open.

**M1.** The hidden nodes of a winner are counted after the nodes from which no output is reached are removed and duplicate links are merged, as the archive import does. The draw is uniform over the winner entries of generations 151 to 200, so a network that won twice is listed twice. A network whose picture protocol 8 would refuse (constant, or not determined in float32), or for which one of its six graphs cannot be drawn, is passed over for the next in the same random order. The difference from the bred networks is printed against their stored composite and against the composite with the live shares recounted.

**M2.** A rewiring is drawn again, as in protocol 8, while its picture is constant or not determined in float32, and a network with no usable rewiring in 100 draws is left out and counted. The three released networks are read one by one and enter neither the primary reading nor the count of check 3. Each network is audited again in the same run as its rewirings, so that both sides count live units the same way. The stored lead over the unrestricted rewirings is recomputed from the stored audits with the live shares of `outputs/paper1/live_unit_recount`.

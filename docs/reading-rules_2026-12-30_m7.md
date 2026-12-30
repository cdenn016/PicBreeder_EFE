# Run M7 of the measurement study: how it is read (written 30 December 2026, before it was run)

The author approved the run on 30 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Question.** In 150 bred networks the proxy composite lies 0.25 standard deviations above rewirings of their own parts. The archive records from which published picture each picture was bred on. M7 asks whether pictures that were bred on through further published sessions lead their rewirings by more than founding pictures do.

## What is known when this is written

All results of protocol 8, M1 and M2. Of the 150 networks of protocol 8, 110 are founding pictures (depth 0), and no lead has been split by depth. The counts of the archive: with 10 to 40 hidden nodes there are 821 founding pictures that qualify, and 339, 177, 108, 77 and 58 families with a network of depth at least 1, 2, 3, 4 and 5, which allow about 299, 170, 102, 77 and 58 size-matched pairs. The depth of 2 was chosen for these counts, to keep enough pairs, and no outcome was looked at.

## What is run

The depth of a network is the number of parents between it and the founding picture of its family. From each family with a network of depth at least 2, 10 to 40 hidden nodes and a usable picture, one is drawn, and it is paired with a founding picture of another family with the same number of hidden nodes, else one more or less. No family enters twice. At most 200 pairs are drawn, which in the counts above means all that are available. Each network gets three rewirings as in protocol 8, from seeds not used before, and all are audited as there. The three released networks are audited again for check 4. No training and no search. Expected time about 1 hour, one job.

    C:/anaconda/python.exe scripts/run_lineage_depth_control.py --num-threads 8

## Checks, read first

1. Every rewiring has the nodes, activations, biases and weights of its network.
2. At least 120 pairs have complete audits.
3. The first rewiring, scored against the other two in place of its network, has a mean whose 95% interval contains zero.
4. The released networks return their stored proxies.

If check 1, 3 or 4 fails, nothing is read until the cause is found. If check 2 fails, the outcome is undecided.

## Tests

The composite of a network is that of protocol 8 against its own rewirings, in units of the pooled standard deviation within the rewirings of both groups. The unit is the pair, whose two families enter no other pair. 95% t interval and sign-flip test with one million sign vectors.

## Primary reading

The mean over pairs of the lead of the deeper network minus that of its founding picture, in this order:

1. The upper 95% limit lies below +0.20: the claim that pictures bred on lead their rewirings by more is refuted.
2. The lower limit lies above zero: it is supported.
3. Otherwise it is undecided.

A supported difference would be a difference between pictures that people chose to publish after one session and after three or more. It would not show by itself that further breeding caused it, since the pictures that others chose to breed on are not a random draw.

## Second readings, described

The lead of each group. The difference without the symmetry energy, for each proxy alone with Holm correction over five, and among the pairs whose deeper network has depth 5 or more. The Spearman correlation between depth and lead among the deeper networks.

# Run M6 of the measurement study: how it is read (written 30 December 2026, before it was run)

The author approved the run on 30 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Question.** Networks that people bred lead rewirings of their own parts by 0.25 standard deviations on the proxy composite (protocol 8), and rewirings that keep every node's degree by 0.27 (M2). A rewiring draws another picture than its network, and the share of distinct maps and the sweep measures depend on the picture. M6 asks whether the lead remains when each network is compared with rewirings that draw much the same picture.

## What is known when this is written

All results of protocol 8, M1 and M2. A trial of the matching was run on eight bred and the three released networks, with 300 and with 2,000 candidates per network; it drew pictures and no audit was made. In it the three nearest of 300 candidates had a median cosine similarity of 0.71 to the network's picture in DINOv2 space and of 2,000 candidates one of 0.75, and they closed a median share of 0.49 and 0.57 of the distance in cosine between the network's picture and those of its stored rewirings. The matched pictures are therefore alike and not copies. No composite against matched rewirings has been computed.

## What is run

The 150 networks of `outputs/paper1/human_bred_control/sample.json` and the three released networks. Each gets 1,000 candidate rewirings drawn as in protocol 8 (the network's activations, weights and biases in another wiring) from seeds not used before. Candidates with a constant picture are dropped. The three candidates whose picture has the highest cosine similarity to the network's in DINOv2 space, and among the usable ones the three nearest in three statistics of the picture (mirror asymmetry, fine detail and contrast), are kept. Each network and the rewirings kept for it are audited as in protocol 8. No training and no search. Expected time about 1 hour, one job.

    C:/anaconda/python.exe scripts/run_picture_matched_control.py --num-threads 8

## Checks, read first

1. Every kept rewiring has the nodes, activations, biases and weights of its network.
2. The median, over the bred networks, of the share of the distance in cosine that the DINOv2 matching closes, $(c_{\mathrm{matched}} - c_{\mathrm{stored}}) / (1 - c_{\mathrm{stored}})$, is at least 0.4.
3. The released networks return their stored proxies.
4. At least 120 of the 150 bred networks have three usable rewirings of each kind.

If check 1 or 3 fails, nothing is read until the cause is found. If check 2 or 4 fails, the outcome is undecided.

## Tests

The unit is the founding root, as in protocol 8. The composite is that of protocol 8: the mean of four standardized components, each the network minus the mean of its matched rewirings. The unit of each component is the pooled standard deviation within the stored, unmatched rewirings of protocol 8 (live units recounted), so that this lead and the lead of 0.25 are on one scale. 95% t interval and sign-flip test with one million sign vectors.

## Primary reading

The composite over the three rewirings nearest in DINOv2 space, in this order:

1. The upper 95% limit lies below +0.20: the claim that bred networks lead rewirings that draw much the same picture is refuted.
2. The lower limit lies above zero: it is supported.
3. Otherwise it is undecided.

A refutation means that the proxies do not separate a bred network from other graphs of its parts that draw a similar picture by as much as the rule asks. It does not show that the wiring plays no part, since matching on the picture conditions on something that the wiring produces, and a picture that needs reused features may be matched only by graphs that reuse them.

## Second readings, described

The lead over the stored rewirings on the same networks and in the same units, and its paired difference from the matched lead. The composite over the rewirings nearest in the three picture statistics. The primary composite in the third of the networks whose matches lie nearest. Each proxy alone with Holm correction over five. The released networks one by one. The similarity and the picture statistics of matched, statistic-matched and stored rewirings.

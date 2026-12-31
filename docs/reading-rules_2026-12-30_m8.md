# Experiment M8, networks bred under random choice: how the run is read (written 30 December 2026, before it was run)

The author approved the run and the download of its twelve files on 30 December 2026. A change to this rule before the run is dated here; after the run it is marked "after the outcome".

**Purpose.** The human-bred networks lead their own rewirings on the composite of the five proxies, by 0.25 [0.15, 0.35] SD over 150 founding families (`outputs/paper1/human_bred_control`). That does not say that the lead comes from the choices people made, because a network grown over many generations by NEAT's mutations might lead its rewirings however its parents were chosen. M8 applies the same comparison to networks whose breeding was steered at random.

**The networks.** The three random-selection runs s3, s4 and s5 (`ag20_tb-1_scheme-toggle_randp2_rmode-all_nopersonalities_fixed-sesh`) of the picbreeder-vlm archive of Earle et al., Hugging Face dataset `picbreeder-vlm/picbreeder-vlm-archive`, CC BY-NC 4.0. The files lie in `data/picbreeder_vlm_random/` and are not committed. They hold 10,731 networks in 2,200 founding families. They were bred by a rebuilt engine and not by the Picbreeder site. It has its own mutation operators and starting networks, it can pass each output through a further activation (`outAct`), and its networks are smaller (a median of 12 hidden nodes in the trial sample against 17 in the human-bred sample). A difference between these networks and the human-bred ones is therefore not a difference of the choosing alone, and the primary reading concerns these networks only.

**Reader and nulls.** `efe_picbreeder/cppn/picbreeder_vlm_archive.py` turns a network into one that the renderer draws as the engine does. Rewirings and growths are drawn from the network without `outAct` and are then given the network's `outAct`, because it is applied after the network and is no part of its wiring. The engine clamps the input of each activation to 60 in absolute value and the renderer does not, which matters for sine and cosine only. A network or a null graph with such an input beyond 60 on the audit's grid is not used.

**What is run.** 150 networks, one per founding family of one run, with 10 to 40 hidden nodes counted without the `outAct` stages, drawn in the order of the human-bred control with seed 20261230. Each has three rewirings and three neutral growths. The paper's random generator is not an arm. The audit and its settings are those of the human-bred control, 1,050 audits and three of the released networks. The command, from the repository root, is

    C:/anaconda/python.exe scripts/run_random_selection_control.py --num-threads 8

into the new folder `outputs/paper1/m8_random_selection`. The expected time is about 1 hour.

**Known when this was written.** All results of the human-bred control and of M1 to M7. The reader was tried on the first thumbnail sheet of each run, 1,200 pictures. Of these, 37 lie beyond the clamp, and all other 1,163 agree with their thumbnails under check 2 below. The allowance of that check for flat pictures, a mean gap below 3 gray levels, was chosen after looking at these pictures, since a picture with almost no variation has no meaningful correlation. The sample stage was run once into a scratch folder to try the script: check 3 passed (a ratio of 0.995), and 9 drawn networks lay beyond the clamp, 2 were constant and 1 was not determined in single precision. No network of a random-selection run has been audited.

**What is expected.** Breeding by splitting links leaves paths that a rewiring destroys, whoever chooses, so that a lead is plausible. This is a guess and decides nothing.

**Checks, read first.** (1) The released networks return their stored proxies. (2) Every network of the first sheet of each run that stays within the clamp agrees with its thumbnail, by a correlation of at least 0.95 or a mean gap below 3 gray levels. (3) The mean depth of the growths is within 20% of that of their originals. (4) The first rewiring scored against the others gives zero within its 95% interval. (parts) Every rewiring and growth has the nodes, activations, biases and weights of its network. (audits) Every audit ran and returned finite proxies. If check 1, 2 or 3 fails, the run stops before the audit of the sample. If check 4, parts or audits fails, the outcome is printed and not read until the cause is found. As in the human-bred control, if the first 50 networks vary more than 1.5 times as much as their rewirings, the sample is 300.

**Tests.** The unit is the founding family. 95% t interval, and a sign-flip test with a million random sign vectors.

**Primary reading.** The composite of the networks over their own rewirings, in pooled SDs within rewirings, as in the human-bred control. The cases are taken in this order:

1. The upper 95% limit lies below 0.20 SD: the claim that networks bred under random choice lead their own rewirings by that much is refuted.
2. The lower limit lies above zero: it is supported that they lead their rewirings.
3. Otherwise it is undecided.

**What follows for the text.** If the claim is refuted, the measurement paper says that this engine did not produce the lead under random choice, that the two archives come from different engines, so that this does not isolate the choosing, and that the lead of the human-bred networks remains a fact about that archive. If it is supported, the paper says that random choice alone gave networks that lead their rewirings, so that the lead of the human-bred networks cannot be read as the mark of what people chose, and it gives the two leads beside each other. If it is undecided, the paper says that this run does not settle whether the lead arises without choosing.

**Second readings.** None changes the primary reading. The composite over the growths. Each proxy alone over the rewirings, with Holm over five, and the composite without symmetry energy. Beside the human-bred networks: their stored lead, the difference of the two leads with each in its own unit, and the lead of the random-selection networks and the difference in the unit of the human-bred sample, all with intervals. The numbers of graphs drawn again and of networks passed over.

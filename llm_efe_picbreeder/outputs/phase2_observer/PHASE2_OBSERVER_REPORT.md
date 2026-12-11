# Phase 2 Report (Table 2 / Hypothesis H1): Epistemic Observer & Anisotropy Ablation

- **Timestamp (UTC):** `2026-12-07T03:53:51Z`
- **Frozen Teacher:** `google/gemma-3-1b-pt` (`L17`, `resid_post`, Trunc `18L`, BF16, KV-cached `V=2` EoT + Tail-Continuation Top-16 exact bandpass NLL) + `google/gemma-scope-2-1b-pt` (`16k` `jumprelu`, `apply_b_dec_to_input=False`, `M=256` curated pos / `A=16` neg controls)
- **Reused Phase-0 Artifact (Read-Only):** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/whitening_and_concepts.pt` (`d_white=128`, `r_rogue=3`, `eta=0.1`, chordal quantiles=`[0.4148, 0.8512, 1.4517]`)
- **Track-2 Substrate & Disjoint Lexicon:** `ConceptDAG` (`max_nodes=24`, `max_depth=6`); `AtomicLexicon.default()` screened strictly disjoint against `991` target SAE trigger tokens -> **`337/370` retained** (`33` removed: exact=`9`, stem=`8`, prefix=`16`; `verify_disjoint() == True`)
- **Protocol:** `5` matched seeds `[42, 137, 256, 512, 1024]` × `150` gens (`pop=48`, `M_par=12`, `mode=flat_branching`, `rank_by=u_detail_eot`, `tau_dup=0.995`) = **`180,000` total evals** across `25` runs (`273.08 min` cumulative CPU wall time on 6 pinned threads).
- **Hypothesis H1 / Phase 2 Verdict:** **`NO-GO / PARTIAL (H1 KILL CRITERION TRIGGERED — MIXED RESULTS)`**

---

## 1. Table 2 — 5-Seed Epistemic Observer & Anisotropy Ablation (`Mean ± 1 SD`, `ddof=1`)

| Epistemic Regime | Archive `eRank` (↑) | RBF Gram `eRank` (↑) | `Vendi (q=1)` (↑) | `KoLeo` (↑) | `Sem. Entropy` (↑) | Lag-10 Revisit (↓) | Mean `V_EoT` (↓) | Valid Niches (↑) | Max `u_detail` (↑) | Top-8 `u_detail` (↑) | DAG Nodes / Depth | Wall / Run (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Frozen BatchBALD** (`full_frozen_batchbald`) | `24.06 ± 2.01` | `13.59 ± 1.44` | `7.04 ± 0.63` | `-1.1058 ± 0.1030` | `2.9375 ± 0.2244` | `0.00631 ± 0.00278` | `0.04349 ± 0.00267` | `39.00 ± 5.34` | `0.9616 ± 0.0058` | `0.9390 ± 0.0071` | `23.6 ± 0.3` / `5.78 ± 0.22` | `582.4 ± 84.4` |
| **Raw Unwhitened RFF** (`raw_unwhitened_rff`) | `27.46 ± 3.69` | `18.35 ± 1.86` | `9.17 ± 0.65` | `-1.0843 ± 0.1115` | `3.5621 ± 0.2736` | `0.02417 ± 0.00785` | `0.06572 ± 0.00563` | `59.20 ± 7.60` | `0.9478 ± 0.0053` | `0.9208 ± 0.0115` | `23.4 ± 0.7` / `5.30 ± 0.38` | `487.7 ± 34.0` |
| **Online-Whitened RFF** (`online_whitened_rff`) | `22.62 ± 1.07` | `10.90 ± 1.02` | `5.66 ± 0.50` | `-1.1288 ± 0.0287` | `2.4814 ± 0.1966` | `0.03238 ± 0.02396` | `0.03948 ± 0.00391` | `32.60 ± 3.29` | `0.9597 ± 0.0101` | `0.9426 ± 0.0179` | `23.8 ± 0.1` / `5.78 ± 0.31` | `668.2 ± 48.5` |
| **Whitened ASAL k-NN** (`whitened_asal_knn`) | `27.21 ± 2.77` | `13.72 ± 1.94` | `6.74 ± 0.88` | `-1.0745 ± 0.0434` | `3.0749 ± 0.4628` | `0.01131 ± 0.00469` | `0.05949 ± 0.00434` | `43.80 ± 8.04` | `0.9601 ± 0.0053` | `0.9425 ± 0.0087` | `23.8 ± 0.1` / `5.17 ± 0.41` | `618.1 ± 22.1` |
| **LLM-as-Judge (Rubric)** (`llm_as_judge`) | `14.73 ± 1.67` | `7.97 ± 1.08` | `4.36 ± 0.54` | `-1.4529 ± 0.0862` | `1.7390 ± 0.2755` | `0.64000 ± 0.14827` | `0.05009 ± 0.01372` | `29.20 ± 5.22` | `0.9513 ± 0.0094` | `0.9288 ± 0.0227` | `23.8 ± 0.1` / `5.83 ± 0.36` | `920.5 ± 144.8` |

### Companion Fixed-Sample Winner-Trajectory Diagnostics (`N = 1,800` Selected Parents/Run in Common Frozen `S^{127}`)

| Epistemic Regime | Winner `eRank` (↑) | Winner RBF `eRank` (↑) | Winner `Vendi` (↑) | Winner `KoLeo` (↑) | Winner `Sem. Ent.` (↑) | Archive Elites `V_EoT` (↓) | Mean Sel. Pairwise `cos` (↓) | Total Niche Elites |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_frozen_batchbald` | `37.69 ± 1.78` | `22.68 ± 1.44` | `7.50 ± 0.49` | `-2.9926 ± 0.4286` | `3.5656 ± 0.2157` | `0.05013 ± 0.00300` | `0.7039 ± 0.0244` | `101.6 ± 13.6` |
| `raw_unwhitened_rff` | `39.08 ± 1.72` | `29.44 ± 0.60` | `11.43 ± 0.33` | `-8.2368 ± 0.2696` | `4.3965 ± 0.1461` | `0.06447 ± 0.00604` | `0.6205 ± 0.0094` | `155.0 ± 18.1` |
| `online_whitened_rff` | `37.38 ± 1.86` | `15.53 ± 1.98` | `5.35 ± 0.60` | `-2.5118 ± 0.0495` | `2.6748 ± 0.3532` | `0.05002 ± 0.00550` | `0.7710 ± 0.0220` | `85.4 ± 6.7` |
| `whitened_asal_knn` | `41.73 ± 1.46` | `21.20 ± 2.45` | `6.96 ± 0.78` | `-4.2519 ± 0.2887` | `3.6259 ± 0.3154` | `0.06148 ± 0.00438` | `0.7022 ± 0.0258` | `112.8 ± 18.1` |
| `llm_as_judge` | `19.29 ± 6.82` | `5.09 ± 1.59` | `2.64 ± 0.52` | `-9.4945 ± 1.1837` | `0.9101 ± 0.4570` | `0.05852 ± 0.00906` | `0.8989 ± 0.0300` | `82.0 ± 13.1` |

---

## 2. Paired 5-Seed Statistical Comparisons (`full_frozen_batchbald` vs. Each Baseline)

Exact `k/5` paired win/tie counts, exact `2^5 = 32` two-sided/one-sided sign-flip permutation `p`-values, `10,000`-resample paired bootstrap 95% CIs on `(Full - Baseline)`, and exact raw-float ratios.

### `full_frozen_batchbald` vs. `raw_unwhitened_rff` (Raw Unwhitened RFF)

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.064 ± 2.006` | `27.460 ± 3.689` | `-3.396` | `1/5` (`0` ties) | `0.8763×` | `0.1875` / `0.9375` | `[-6.535, -0.100]` |
| RBF Gram eRank (↑) | `13.593 ± 1.437` | `18.351 ± 1.861` | `-4.758` | `0/5` (`0` ties) | `0.7407×` | `0.0625` / `1.0000` | `[-6.552, -2.964]` |
| Vendi Score (↑) | `7.036 ± 0.626` | `9.167 ± 0.646` | `-2.132` | `0/5` (`0` ties) | `0.7675×` | `0.0625` / `1.0000` | `[-2.813, -1.467]` |
| Archive KoLeo (↑) | `-1.1058 ± 0.1030` | `-1.0843 ± 0.1115` | `-0.0216` | `3/5` (`0` ties) | `1.0199×` | `0.8125` / `0.6250` | `[-0.1444, 0.0868]` |
| Semantic Entropy (↑) | `2.9375 ± 0.2244` | `3.5621 ± 0.2736` | `-0.6246` | `0/5` (`0` ties) | `0.8247×` | `0.0625` / `1.0000` | `[-0.8747, -0.3745]` |
| Lag-10 Revisit (↓) | `0.00631 ± 0.00278` | `0.02417 ± 0.00785` | `-0.01786` | `5/5` (`0` ties) | `0.2611×` | `0.0625` / `0.0312` | `[-0.02500, -0.01190]` |
| Mean V_EoT (↓) | `0.04349 ± 0.00267` | `0.06572 ± 0.00563` | `-0.02223` | `5/5` (`0` ties) | `0.6617×` | `0.0625` / `0.0312` | `[-0.02700, -0.01785]` |
| Occupied Niches (↑) | `39.00 ± 5.34` | `59.20 ± 7.60` | `-20.20` | `0/5` (`0` ties) | `0.6588×` | `0.0625` / `1.0000` | `[-27.20, -13.20]` |
| Max u_detail (↑) | `0.9616 ± 0.0058` | `0.9478 ± 0.0053` | `+0.0139` | `4/5` (`0` ties) | `1.0147×` | `0.1250` / `0.0625` | `[0.0062, 0.0184]` |
| Top-8 u_detail (↑) | `0.9390 ± 0.0071` | `0.9208 ± 0.0115` | `+0.0182` | `4/5` (`0` ties) | `1.0197×` | `0.1250` / `0.0625` | `[0.0056, 0.0266]` |
| Winner KoLeo (↑) | `-2.9926 ± 0.4286` | `-8.2368 ± 0.2696` | `+5.2441` | `5/5` (`0` ties) | `0.3633×` | `0.0625` / `0.0312` | `[4.8793, 5.7170]` |
| Winner RBF eRank (↑) | `22.681 ± 1.436` | `29.442 ± 0.598` | `-6.761` | `0/5` (`0` ties) | `0.7704×` | `0.0625` / `1.0000` | `[-8.177, -5.375]` |

### `full_frozen_batchbald` vs. `online_whitened_rff` (Online-Whitened RFF)

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.064 ± 2.006` | `22.620 ± 1.070` | `+1.444` | `3/5` (`0` ties) | `1.0638×` | `0.3125` / `0.1562` | `[-0.394, 3.282]` |
| RBF Gram eRank (↑) | `13.593 ± 1.437` | `10.899 ± 1.019` | `+2.694` | `5/5` (`0` ties) | `1.2472×` | `0.0625` / `0.0312` | `[1.751, 3.874]` |
| Vendi Score (↑) | `7.036 ± 0.626` | `5.659 ± 0.496` | `+1.376` | `5/5` (`0` ties) | `1.2432×` | `0.0625` / `0.0312` | `[0.923, 1.903]` |
| Archive KoLeo (↑) | `-1.1058 ± 0.1030` | `-1.1288 ± 0.0287` | `+0.0230` | `4/5` (`0` ties) | `0.9796×` | `0.7500` / `0.3750` | `[-0.0894, 0.0981]` |
| Semantic Entropy (↑) | `2.9375 ± 0.2244` | `2.4814 ± 0.1966` | `+0.4561` | `5/5` (`0` ties) | `1.1838×` | `0.0625` / `0.0312` | `[0.2236, 0.6886]` |
| Lag-10 Revisit (↓) | `0.00631 ± 0.00278` | `0.03238 ± 0.02396` | `-0.02607` | `5/5` (`0` ties) | `0.1949×` | `0.0625` / `0.0312` | `[-0.04655, -0.01429]` |
| Mean V_EoT (↓) | `0.04349 ± 0.00267` | `0.03948 ± 0.00391` | `+0.00401` | `0/5` (`0` ties) | `1.1015×` | `0.0625` / `1.0000` | `[0.00193, 0.00607]` |
| Occupied Niches (↑) | `39.00 ± 5.34` | `32.60 ± 3.29` | `+6.40` | `4/5` (`1` ties) | `1.1963×` | `0.1250` / `0.0625` | `[2.20, 11.60]` |
| Max u_detail (↑) | `0.9616 ± 0.0058` | `0.9597 ± 0.0101` | `+0.0019` | `3/5` (`0` ties) | `1.0020×` | `0.6250` / `0.3125` | `[-0.0030, 0.0071]` |
| Top-8 u_detail (↑) | `0.9390 ± 0.0071` | `0.9426 ± 0.0179` | `-0.0036` | `1/5` (`0` ties) | `0.9962×` | `0.6875` / `0.6875` | `[-0.0139, 0.0115]` |
| Winner KoLeo (↑) | `-2.9926 ± 0.4286` | `-2.5118 ± 0.0495` | `-0.4809` | `1/5` (`0` ties) | `1.1914×` | `0.1250` / `0.9688` | `[-0.7713, -0.1510]` |
| Winner RBF eRank (↑) | `22.681 ± 1.436` | `15.526 ± 1.984` | `+7.155` | `5/5` (`0` ties) | `1.4608×` | `0.0625` / `0.0312` | `[6.190, 8.302]` |

### `full_frozen_batchbald` vs. `whitened_asal_knn` (Whitened ASAL k-NN)

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.064 ± 2.006` | `27.207 ± 2.767` | `-3.143` | `2/5` (`0` ties) | `0.8845×` | `0.2500` / `0.9062` | `[-6.294, 0.018]` |
| RBF Gram eRank (↑) | `13.593 ± 1.437` | `13.718 ± 1.935` | `-0.125` | `3/5` (`0` ties) | `0.9909×` | `0.9375` / `0.5625` | `[-2.544, 1.842]` |
| Vendi Score (↑) | `7.036 ± 0.626` | `6.744 ± 0.875` | `+0.292` | `4/5` (`0` ties) | `1.0432×` | `0.6875` / `0.3438` | `[-0.840, 1.188]` |
| Archive KoLeo (↑) | `-1.1058 ± 0.1030` | `-1.0745 ± 0.0434` | `-0.0314` | `3/5` (`0` ties) | `1.0292×` | `0.6875` / `0.6875` | `[-0.1028, 0.0237]` |
| Semantic Entropy (↑) | `2.9375 ± 0.2244` | `3.0749 ± 0.4628` | `-0.1374` | `3/5` (`0` ties) | `0.9553×` | `0.7500` / `0.6562` | `[-0.6130, 0.3145]` |
| Lag-10 Revisit (↓) | `0.00631 ± 0.00278` | `0.01131 ± 0.00469` | `-0.00500` | `4/5` (`0` ties) | `0.5579×` | `0.1250` / `0.0625` | `[-0.00845, -0.00155]` |
| Mean V_EoT (↓) | `0.04349 ± 0.00267` | `0.05949 ± 0.00434` | `-0.01601` | `5/5` (`0` ties) | `0.7310×` | `0.0625` / `0.0312` | `[-0.01962, -0.01217]` |
| Occupied Niches (↑) | `39.00 ± 5.34` | `43.80 ± 8.04` | `-4.80` | `2/5` (`0` ties) | `0.8904×` | `0.3750` / `0.8438` | `[-11.60, 2.60]` |
| Max u_detail (↑) | `0.9616 ± 0.0058` | `0.9601 ± 0.0053` | `+0.0015` | `3/5` (`0` ties) | `1.0016×` | `0.7500` / `0.3750` | `[-0.0040, 0.0071]` |
| Top-8 u_detail (↑) | `0.9390 ± 0.0071` | `0.9425 ± 0.0087` | `-0.0035` | `2/5` (`0` ties) | `0.9963×` | `0.3750` / `0.8438` | `[-0.0101, 0.0026]` |
| Winner KoLeo (↑) | `-2.9926 ± 0.4286` | `-4.2519 ± 0.2887` | `+1.2593` | `5/5` (`0` ties) | `0.7038×` | `0.0625` / `0.0312` | `[0.7657, 1.8228]` |
| Winner RBF eRank (↑) | `22.681 ± 1.436` | `21.198 ± 2.453` | `+1.483` | `4/5` (`0` ties) | `1.0699×` | `0.3125` / `0.1562` | `[-0.969, 3.548]` |

### `full_frozen_batchbald` vs. `llm_as_judge` (LLM-as-Judge (Rubric))

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.064 ± 2.006` | `14.732 ± 1.672` | `+9.332` | `5/5` (`0` ties) | `1.6335×` | `0.0625` / `0.0312` | `[8.097, 10.612]` |
| RBF Gram eRank (↑) | `13.593 ± 1.437` | `7.968 ± 1.084` | `+5.625` | `5/5` (`0` ties) | `1.7059×` | `0.0625` / `0.0312` | `[4.664, 6.369]` |
| Vendi Score (↑) | `7.036 ± 0.626` | `4.358 ± 0.544` | `+2.678` | `5/5` (`0` ties) | `1.6146×` | `0.0625` / `0.0312` | `[2.472, 2.889]` |
| Archive KoLeo (↑) | `-1.1058 ± 0.1030` | `-1.4529 ± 0.0862` | `+0.3470` | `5/5` (`0` ties) | `0.7611×` | `0.0625` / `0.0312` | `[0.3224, 0.3717]` |
| Semantic Entropy (↑) | `2.9375 ± 0.2244` | `1.7390 ± 0.2755` | `+1.1986` | `5/5` (`0` ties) | `1.6892×` | `0.0625` / `0.0312` | `[1.1144, 1.2872]` |
| Lag-10 Revisit (↓) | `0.00631 ± 0.00278` | `0.64000 ± 0.14827` | `-0.63369` | `5/5` (`0` ties) | `0.0099×` | `0.0625` / `0.0312` | `[-0.74929, -0.51810]` |
| Mean V_EoT (↓) | `0.04349 ± 0.00267` | `0.05009 ± 0.01372` | `-0.00660` | `3/5` (`0` ties) | `0.8682×` | `0.3750` / `0.1875` | `[-0.01823, 0.00148]` |
| Occupied Niches (↑) | `39.00 ± 5.34` | `29.20 ± 5.22` | `+9.80` | `4/5` (`0` ties) | `1.3356×` | `0.1250` / `0.0625` | `[2.20, 17.60]` |
| Max u_detail (↑) | `0.9616 ± 0.0058` | `0.9513 ± 0.0094` | `+0.0104` | `4/5` (`0` ties) | `1.0109×` | `0.1250` / `0.0625` | `[0.0016, 0.0215]` |
| Top-8 u_detail (↑) | `0.9390 ± 0.0071` | `0.9288 ± 0.0227` | `+0.0102` | `4/5` (`0` ties) | `1.0110×` | `0.3125` / `0.1562` | `[-0.0017, 0.0260]` |
| Winner KoLeo (↑) | `-2.9926 ± 0.4286` | `-9.4945 ± 1.1837` | `+6.5018` | `5/5` (`0` ties) | `0.3152×` | `0.0625` / `0.0312` | `[5.6800, 7.4467]` |
| Winner RBF eRank (↑) | `22.681 ± 1.436` | `5.091 ± 1.586` | `+17.590` | `5/5` (`0` ties) | `4.4553×` | `0.0625` / `0.0312` | `[16.527, 19.105]` |

---

## 3. Brutally Honest Hypothesis H1 / Phase 2 Go/No-Go Verdict

- **Status:** **`NO-GO / PARTIAL (H1 KILL CRITERION TRIGGERED — MIXED RESULTS)`**
- **Headline:** 3/5 Phase 2 gates passed, but 1 hard H1 kill criterion(a) fired (strictly per 00_MASTER_RESEARCH_PLAN.md §5.3; report all raw numbers and mechanistic divergence candidly).

### Gate-by-Gate Audit (`00_MASTER_RESEARCH_PLAN.md` §5.2–5.3)
- G1 (Lag-10 Revisit < 0.01 on 5/5): passed=True (5/5 seeds < 0.01; mean=0.00631, max=0.00952).
- G2 (Beats Raw Unwhitened on KoLeo & Gram eRank >= 4/5): passed=False (Archive KoLeo 3/5, RBF Gram eRank 0/5, Cov eRank 1/5; Winner KoLeo 5/5, Winner RBF eRank 0/5).
- G3 (Beats Online-Whitened on KoLeo & Gram eRank >= 4/5): passed=True (Archive KoLeo 4/5, RBF Gram eRank 5/5, Lag-10 Revisit 5/5; Online>=Frozen on both=0/5; Winner KoLeo 1/5).
- G4 (Beats ASAL k-NN on KoLeo & EoT Jitter V_EoT >= 4/5): passed=False (Archive KoLeo 3/5, Winner V_EoT 5/5, Archive V_EoT 5/5; Winner KoLeo 5/5).
- G5 (Beats LLM-as-Judge anti-stalling >= 4/5): passed=True (Archive KoLeo 5/5, RBF Gram eRank 5/5, Vendi 5/5, Lag-10 Revisit 5/5, Niches 4/5).

### Kill-Criterion Checks Fired
- **TRIGGERED:** Kill check (H1 vs Raw Unwhitened): KoLeo wins=3/5, RBF Gram eRank wins=0/5, Cov eRank wins=1/5 (required >=4/5).

### Mechanistic Diagnostics
- **Online-Whitened RFF (`online_whitened_rff`):** Executed `9.0` PCA/shrinkage refits per run (every 15 gens without transporting `Lambda_t`; per-seed refits: `[9, 9, 9, 9, 9]`).
- **LLM-as-Judge (`llm_as_judge`):** Final rolling-window log-prob rubric margin `mean ± SD = 0.9085 ± 0.0977`, final cached prompt prefix tokens per seed: `[385, 385, 385, 385, 385]`.
- **Lexicon Disjointness Screening:** Removed `33` overlapping primitives (`ctx:cavern, ctx:colony, ctx:island, ent:band, ent:barrier, ent:boundary, ent:cell, ent:draft, proc:converge, proc:convert, proc:emerge, proc:partition`, ... +21 more), retaining `337` primitives across slots `{'ENTITIES': 110, 'PROPERTIES': 73, 'PROCESSES': 63, 'RELATIONS': 42, 'CONTEXTS': 49}` with `verify_disjoint() == True`.

### Candid Mechanistic Diagnosis (Archive vs. Selected-Winner Geometry)
- **Confirmed Strengths (Anti-Loop, Theorem 3B, Anti-Sycophancy, Jitter Control):** `full_frozen_batchbald` is the **only** regime achieving Lag-10 revisit `< 0.01` on `5/5` seeds (`0.00631` vs. Raw `0.02417` [`3.83×` lower, `5/5`], Online `0.03238` [`5.13×` lower, `5/5`], ASAL k-NN `0.01131` [`1.79×` lower, `4/5`], and LLM-as-Judge `0.64000` [`101.4×` lower, `5/5`]). It live-confirms **Theorem 3B** against `online_whitened_rff` (`5/5` higher Archive RBF Gram eRank `1.25×`, `5/5` Vendi `1.24×`, `5/5` Semantic Entropy, `4/5` Archive KoLeo, `5/5` lower revisit), live-reproduces **VLM-Picbreeder/QDAIF collapse** on `llm_as_judge` (`5/5` across every diversity & revisit metric), and cuts selected-winner EoT jitter `V_EoT` `5/5` vs. both `raw_unwhitened_rff` (`1.51×` lower) and `whitened_asal_knn` (`1.37×` lower).
- **Hard Kill Criterion / Honest Refutation (`full_frozen_batchbald` vs. `raw_unwhitened_rff` on Archive Breadth):** Despite dominating `raw_unwhitened_rff` by **`+5.24` nats** on fixed-sample Winner-Trajectory KoLeo (`5/5`, `p_one=0.0312`), `3.83×` lower Lag-10 revisit (`5/5`), `1.51×` lower `V_EoT` (`5/5`), and higher elite quality (`Max`/`Top-8 u_detail` `4/5`), `full_frozen_batchbald` **lost `0/5`** to `raw_unwhitened_rff` on Archive RBF Gram eRank (`13.59` vs `18.35`), Archive Vendi (`7.04` vs `9.17`), and Occupied Valid Niches (`39.0` vs `59.2`), winning only `3/5` on Archive KoLeo. Mechanistically, raw anisotropic collapse (`cos ~ 0.996`) flattens `raw_unwhitened_rff`'s epistemic BALD landscape and omits whitened jitter suppression (`V_EoT = 0.0657` vs `0.0435`), turning parent selection into high-jitter, duplicate-heavy (`Winner KoLeo = -8.24`) quasi-random drift that scatters shallower (`5.30D` vs `5.78D`), lower-detail sentences into more niche buckets—whereas `full_frozen_batchbald`'s strong `alpha_jit=2.0` + whitened BALD concentrates on low-jitter, deeper multi-clause structures.
- **Archive KoLeo vs. Winner KoLeo Decoupling (`whitened_asal_knn`):** Against `whitened_asal_knn`, `full_frozen_batchbald` wins `5/5` on fixed-sample Winner KoLeo (`+1.26` nats, `p_one=0.0312`) and `5/5` on `V_EoT` (`1.37×` lower), but wins only `3/5` on Archive KoLeo (`-1.1058` vs `-1.0745`) because `SymmetricConceptArchive`'s built-in `tau_dup=0.995` cosine deduplication and 3-slot niche cap already regularize spacing among archived elites.

---

## 4. Sample Realized Top-5 Elite Propositions (Seed `42`)

### Full Frozen BatchBALD (`full_frozen_batchbald`)
1. **[c066_weight]** (`u_detail=0.9613`, `margin=0.9613`, `r_nat=0.000`, gen `134`, `24N/6D`): "Within an orchard, a clasp is triggered by a fine, fragile ballast, rather than a serrated, ambient magnet diverting a foil; and it deflects a gauge."
2. **[c032_ing]** (`u_detail=0.9563`, `margin=0.9563`, `r_nat=0.000`, gen `130`, `24N/5D`): "Within a canyon, a delicate magnet adapts to a corrugated, serrated gear, rather than an agile, mobile gauge deflecting a concentric chord; and it diverges from a beam."
3. **[c023_focus]** (`u_detail=0.9486`, `margin=0.9486`, `r_nat=0.000`, gen `49`, `24N/5D`): "Within a kiln, an agile, ambient cage adapts to it, rather than a fragile, serrated magnet diverting a beam."
4. **[c019_tissues]** (`u_detail=0.9404`, `margin=0.9404`, `r_nat=0.000`, gen `106`, `24N/5D`): "Within a kiln, an inner, fluid artery adapts to it, rather than a laminar, serrated magnet yielding to a beam."
5. **[c056_formation]** (`u_detail=0.9370`, `margin=0.9370`, `r_nat=0.000`, gen `106`, `24N/6D`): "Within a reef, a plume carves a pliant, spiral lattice, rather than an orbit deflecting a helix."

### Raw Unwhitened RFF (`raw_unwhitened_rff`)
1. **[c066_weight]** (`u_detail=0.9417`, `margin=0.9417`, `r_nat=0.000`, gen `22`, `15N/5D`): "Within a glacier, a slender, inert magnet ignites an arc, even as it yields to a flux."
2. **[c167_units]** (`u_detail=0.9383`, `margin=0.9383`, `r_nat=0.000`, gen `25`, `16N/6D`): "Within a glacier, a slender, inert needle ignites an arc, even as it elevates itself."
3. **[c170_barriers]** (`u_detail=0.9128`, `margin=0.9128`, `r_nat=0.000`, gen `125`, `21N/6D`): "Within a corridor, a serrated, malleable magnet ignites an impulse with a smooth plume, unless a blade encloses it with a damper."
4. **[c221_gigantic]** (`u_detail=0.9093`, `margin=0.9093`, `r_nat=0.000`, gen `129`, `20N/6D`): "Within a kiln, an acoustic clockwork ignites a fine plume, rather than it building upon what is there."
5. **[c054_tunnels]** (`u_detail=0.9090`, `margin=0.9090`, `r_nat=0.000`, gen `145`, `21N/5D`): "Within a kiln, a magnet ignites a narrow, beveled cavity, before it couples a furrow."

### Online-Whitened RFF (`online_whitened_rff`)
1. **[c066_weight]** (`u_detail=0.9632`, `margin=0.9632`, `r_nat=0.000`, gen `24`, `24N/6D`): "Within a kiln, a chisel adapts to a fine, agile orbit, rather than a capsule isolating a cylinder."
2. **[c054_tunnels]** (`u_detail=0.9563`, `margin=0.9563`, `r_nat=0.000`, gen `53`, `23N/6D`): "Within a fjord, a capsule carves a ribbed, interlaced magnet, rather than a collar reshaping a fine, fluted orbit; and it oscillates near a cylinder, while it ignites a ductile cavity, rather than it guiding itself."
3. **[c032_ing]** (`u_detail=0.9498`, `margin=0.9498`, `r_nat=0.000`, gen `55`, `24N/6D`): "Within an orchard, a magnet carves a porous, interlaced gauge, rather than a chisel reshaping a narrow, dense cavity, while an artery disperses a ductile crust, rather than it redirecting a curved lattice."
4. **[c056_formation]** (`u_detail=0.9497`, `margin=0.9497`, `r_nat=0.000`, gen `82`, `24N/6D`): "Within an orchard, a concentric magnet carves a ribbed, luminous crystal, rather than it adapting to a narrow, fluted orbit, while a cavity aligns it, rather than it transforming into itself."
5. **[c138_juxtap]** (`u_detail=0.9441`, `margin=0.9441`, `r_nat=0.000`, gen `39`, `24N/5D`): "Within a kiln, a magnet carves a spiral, interlaced nozzle, rather than a chisel adapting to an agile, curved chain; and it isolates a helix, while a cavity aligns it, rather than it transforming into itself."

### Whitened ASAL k-NN (`whitened_asal_knn`)
1. **[c032_ing]** (`u_detail=0.9676`, `margin=0.9676`, `r_nat=0.000`, gen `106`, `21N/6D`): "Within a forge, a folded, luminous magnet adapts to a furrow, rather than a blade interlocking with a narrow, faint gauge, while a ribbed cavity diverges from it, rather than it resembling a helical crust with an interlaced, serrated prism."
2. **[c056_formation]** (`u_detail=0.9608`, `margin=0.9608`, `r_nat=0.000`, gen `106`, `24N/6D`): "Within a glacier, a corrugated, luminous lattice adapts to a furrow, rather than a narrow, faint magnet aligning a helical gauge, while it depends on itself, rather than an artery carving a crust."
3. **[c221_gigantic]** (`u_detail=0.9589`, `margin=0.9589`, `r_nat=0.000`, gen `141`, `24N/5D`): "Within a glacier, a magnet adapts to a narrow, faint chain, rather than a folded, luminous orbit enclosing it."
4. **[c066_weight]** (`u_detail=0.9585`, `margin=0.9585`, `r_nat=0.000`, gen `76`, `24N/5D`): "Within a harbor, a damper adapts to a muted anchor, unless a flux propels a narrow, etched chain with a conductive, spiral magnet."
5. **[c054_tunnels]** (`u_detail=0.9561`, `margin=0.9561`, `r_nat=0.000`, gen `108`, `24N/6D`): "Within a glacier, a silent, luminous magnet adapts to a furrow, rather than a needle aligning a narrow, faint gauge, while a ribbed cavity diverges from it, rather than it carving a helical crust with a prism."

### LLM-as-Judge (Rubric) (`llm_as_judge`)
1. **[c122_obarb]** (`u_detail=0.9539`, `margin=0.9539`, `r_nat=0.000`, gen `113`, `24N/6D`): "Within a reef, a delicate, flexible branch adapts to a hinge, unless it encloses a pliant, luminous aperture with it."
2. **[c066_weight]** (`u_detail=0.9506`, `margin=0.9506`, `r_nat=0.000`, gen `126`, `24N/6D`): "Within a reef, a delicate, taut branch adapts to an ambient coil, until it yields to a mineral, porous artery with it."
3. **[c032_ing]** (`u_detail=0.9480`, `margin=0.9480`, `r_nat=0.000`, gen `122`, `24N/6D`): "Within a reef, a delicate, radial branch adapts to a smooth coil, until it yields to a modular, mineral artery with it."
4. **[c221_gigantic]** (`u_detail=0.9422`, `margin=0.9422`, `r_nat=0.000`, gen `27`, `24N/6D`): "Within a reef, a delicate, radial branch adapts to a sparse paddle, rather than it yielding to a modular, mineral harness with it."
5. **[c019_tissues]** (`u_detail=0.9419`, `margin=0.9419`, `r_nat=0.000`, gen `102`, `24N/6D`): "Within a reef, a flexible, ribbed branch adapts to it, rather than a nested, glazed husk enclosing a pliant, luminous aperture with it."

---

## 5. Artifacts (Repo-Relative POSIX Paths, Zero Privacy Leaks)
- Config: `llm_efe_picbreeder/configs/phase2_observer_ablation.yaml`
- Summary JSON: `llm_efe_picbreeder/outputs/phase2_observer/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase2_observer/summary.csv`
- Publication Figure: `llm_efe_picbreeder/outputs/phase2_observer/figures/phase2_observer_ablation.png`
- Per-Run Checkpoints: `llm_efe_picbreeder/outputs/phase2_observer/runs/`

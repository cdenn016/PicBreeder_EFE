# Phase 2 Report (Table 2 / Hypothesis H1): Epistemic Observer & Anisotropy Ablation

- **Timestamp (UTC):** `2026-12-10T19:52:20Z`
- **Frozen Teacher:** `google/gemma-3-1b-pt` (`L17`, `resid_post`, Trunc `18L`, BF16, KV-cached `V=2` EoT + Tail-Continuation Top-16 exact bandpass NLL) + `google/gemma-scope-2-1b-pt` (`16k` `jumprelu`, `apply_b_dec_to_input=False`, `M=256` curated pos / `A=16` neg controls)
- **Reused Phase-0 Artifact (Read-Only):** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/whitening_and_concepts.pt` (`d_white=128`, `r_rogue=3`, `eta=0.1`, chordal quantiles=`[0.4149, 0.8512, 1.4517]`)
- **Track-2 Substrate & Disjoint Lexicon:** `ConceptDAG` (`max_nodes=24`, `max_depth=6`); `AtomicLexicon.default()` screened strictly disjoint against `991` target SAE trigger tokens -> **`337/370` retained** (`33` removed: exact=`9`, stem=`8`, prefix=`16`; `verify_disjoint() == True`)
- **Protocol:** `5` matched seeds `[42, 137, 256, 512, 1024]` × `150` gens (`pop=48`, `M_par=12`, `mode=flat_branching`, `rank_by=u_detail_eot`, `tau_dup=0.995`) = **`180,000` total evals** across `25` runs (`265.88 min` cumulative CPU wall time on 6 pinned threads).
- **Hypothesis H1 / Phase 2 Verdict:** **`NO-GO / PARTIAL (H1 KILL CRITERION TRIGGERED — MIXED RESULTS)`**

---

## 1. Table 2 — 5-Seed Epistemic Observer & Anisotropy Ablation (`Mean ± 1 SD`, `ddof=1`)

| Epistemic Regime | Archive `eRank` (↑) | RBF Gram `eRank` (↑) | `Vendi (q=1)` (↑) | `KoLeo` (↑) | `Sem. Entropy` (↑) | Lag-10 Revisit (↓) | Mean `V_EoT` (↓) | Valid Niches (↑) | Max `u_detail` (↑) | Top-8 `u_detail` (↑) | DAG Nodes / Depth | Wall / Run (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Frozen BatchBALD** (`full_frozen_batchbald`) | `24.32 ± 3.27` | `13.75 ± 0.88` | `7.24 ± 0.18` | `-1.1850 ± 0.0500` | `3.1221 ± 0.2319` | `0.01131 ± 0.00421` | `0.04740 ± 0.00223` | `40.00 ± 5.39` | `0.9531 ± 0.0068` | `0.9321 ± 0.0078` | `23.5 ± 0.4` / `5.32 ± 0.82` | `602.0 ± 61.6` |
| **Raw Unwhitened RFF** (`raw_unwhitened_rff`) | `28.21 ± 1.02` | `18.96 ± 1.70` | `9.74 ± 0.73` | `-1.0949 ± 0.0618` | `3.6327 ± 0.1576` | `0.01476 ± 0.00516` | `0.06692 ± 0.00408` | `59.20 ± 5.81` | `0.9484 ± 0.0102` | `0.9254 ± 0.0110` | `22.7 ± 2.2` / `5.62 ± 0.55` | `464.6 ± 21.1` |
| **Online-Whitened RFF** (`online_whitened_rff`) | `22.46 ± 2.31` | `11.86 ± 2.37` | `6.07 ± 0.99` | `-1.2138 ± 0.0427` | `2.5069 ± 0.3861` | `0.04190 ± 0.01607` | `0.04327 ± 0.00483` | `38.20 ± 12.30` | `0.9470 ± 0.0200` | `0.9304 ± 0.0203` | `23.6 ± 0.2` / `5.96 ± 0.09` | `625.0 ± 65.6` |
| **Whitened ASAL k-NN** (`whitened_asal_knn`) | `24.54 ± 3.67` | `13.07 ± 1.13` | `6.73 ± 0.46` | `-1.1421 ± 0.0960` | `2.9655 ± 0.2728` | `0.02119 ± 0.01159` | `0.06275 ± 0.00328` | `38.80 ± 2.17` | `0.9631 ± 0.0100` | `0.9455 ± 0.0103` | `23.8 ± 0.2` / `6.00 ± 0.00` | `512.5 ± 68.0` |
| **LLM-as-Judge (Rubric)** (`llm_as_judge`) | `14.08 ± 3.24` | `7.85 ± 1.17` | `4.50 ± 0.54` | `-1.4610 ± 0.0901` | `2.0031 ± 0.3023` | `0.66643 ± 0.20739` | `0.05154 ± 0.00504` | `27.00 ± 5.24` | `0.9575 ± 0.0079` | `0.9330 ± 0.0127` | `23.7 ± 0.2` / `5.99 ± 0.02` | `986.5 ± 288.5` |

### Companion Fixed-Sample Winner-Trajectory Diagnostics (`N = 1,800` Selected Parents/Run in Common Frozen `S^{127}`)

| Epistemic Regime | Winner `eRank` (↑) | Winner RBF `eRank` (↑) | Winner `Vendi` (↑) | Winner `KoLeo` (↑) | Winner `Sem. Ent.` (↑) | Archive Elites `V_EoT` (↓) | Mean Sel. Pairwise `cos` (↓) | Total Niche Elites |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_frozen_batchbald` | `38.50 ± 2.45` | `22.78 ± 1.20` | `7.67 ± 0.38` | `-3.3910 ± 0.2640` | `3.7435 ± 0.0999` | `0.05569 ± 0.00193` | `0.7079 ± 0.0090` | `105.4 ± 13.9` |
| `raw_unwhitened_rff` | `39.72 ± 0.44` | `30.24 ± 1.60` | `11.98 ± 0.71` | `-8.4646 ± 0.1799` | `4.4368 ± 0.1792` | `0.06888 ± 0.00431` | `0.6122 ± 0.0133` | `153.0 ± 19.5` |
| `online_whitened_rff` | `35.88 ± 2.24` | `17.82 ± 2.93` | `6.26 ± 1.09` | `-2.9906 ± 0.2340` | `3.0626 ± 0.2464` | `0.05188 ± 0.00336` | `0.7431 ± 0.0291` | `103.2 ± 33.0` |
| `whitened_asal_knn` | `38.72 ± 2.54` | `20.75 ± 1.04` | `6.98 ± 0.31` | `-5.1598 ± 0.3248` | `3.6049 ± 0.2505` | `0.06491 ± 0.00468` | `0.7084 ± 0.0089` | `104.2 ± 9.2` |
| `llm_as_judge` | `17.94 ± 6.80` | `4.98 ± 2.54` | `2.51 ± 0.88` | `-9.5176 ± 2.2384` | `1.0090 ± 0.6937` | `0.06134 ± 0.00677` | `0.9086 ± 0.0467` | `73.6 ± 17.9` |

---

## 2. Paired 5-Seed Statistical Comparisons (`full_frozen_batchbald` vs. Each Baseline)

Exact `k/5` paired win/tie counts, exact `2^5 = 32` two-sided/one-sided sign-flip permutation `p`-values, `10,000`-resample paired bootstrap 95% CIs on `(Full - Baseline)`, and exact raw-float ratios.

### `full_frozen_batchbald` vs. `raw_unwhitened_rff` (Raw Unwhitened RFF)

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.321 ± 3.265` | `28.212 ± 1.015` | `-3.892` | `2/5` (`0` ties) | `0.8621×` | `0.2500` / `0.9062` | `[-8.468, 0.684]` |
| RBF Gram eRank (↑) | `13.754 ± 0.876` | `18.960 ± 1.704` | `-5.207` | `0/5` (`0` ties) | `0.7254×` | `0.0625` / `1.0000` | `[-7.984, -2.429]` |
| Vendi Score (↑) | `7.237 ± 0.179` | `9.739 ± 0.725` | `-2.502` | `0/5` (`0` ties) | `0.7431×` | `0.0625` / `1.0000` | `[-3.438, -1.565]` |
| Archive KoLeo (↑) | `-1.1850 ± 0.0500` | `-1.0949 ± 0.0618` | `-0.0901` | `1/5` (`0` ties) | `1.0823×` | `0.1250` / `0.9688` | `[-0.1996, 0.0194]` |
| Semantic Entropy (↑) | `3.1221 ± 0.2319` | `3.6327 ± 0.1576` | `-0.5107` | `0/5` (`0` ties) | `0.8594×` | `0.0625` / `1.0000` | `[-0.7717, -0.2497]` |
| Lag-10 Revisit (↓) | `0.01131 ± 0.00421` | `0.01476 ± 0.00516` | `-0.00345` | `4/5` (`0` ties) | `0.7661×` | `0.1250` / `0.0625` | `[-0.00713, 0.00022]` |
| Mean V_EoT (↓) | `0.04740 ± 0.00223` | `0.06692 ± 0.00408` | `-0.01953` | `5/5` (`0` ties) | `0.7082×` | `0.0625` / `0.0312` | `[-0.02465, -0.01440]` |
| Occupied Niches (↑) | `40.00 ± 5.39` | `59.20 ± 5.81` | `-19.20` | `0/5` (`0` ties) | `0.6757×` | `0.0625` / `1.0000` | `[-30.35, -8.05]` |
| Max u_detail (↑) | `0.9531 ± 0.0068` | `0.9484 ± 0.0102` | `+0.0047` | `4/5` (`0` ties) | `1.0049×` | `0.3125` / `0.1562` | `[-0.0074, 0.0167]` |
| Top-8 u_detail (↑) | `0.9321 ± 0.0078` | `0.9254 ± 0.0110` | `+0.0067` | `4/5` (`0` ties) | `1.0073×` | `0.1250` / `0.0625` | `[-0.0010, 0.0145]` |
| Winner KoLeo (↑) | `-3.3910 ± 0.2640` | `-8.4646 ± 0.1799` | `+5.0736` | `5/5` (`0` ties) | `0.4006×` | `0.0625` / `0.0312` | `[4.6272, 5.5200]` |
| Winner RBF eRank (↑) | `22.781 ± 1.204` | `30.238 ± 1.597` | `-7.457` | `0/5` (`0` ties) | `0.7534×` | `0.0625` / `1.0000` | `[-9.320, -5.594]` |

### `full_frozen_batchbald` vs. `online_whitened_rff` (Online-Whitened RFF)

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.321 ± 3.265` | `22.459 ± 2.313` | `+1.861` | `3/5` (`0` ties) | `1.0829×` | `0.5625` / `0.2812` | `[-4.816, 8.538]` |
| RBF Gram eRank (↑) | `13.754 ± 0.876` | `11.856 ± 2.373` | `+1.898` | `4/5` (`0` ties) | `1.1600×` | `0.2500` / `0.1250` | `[-1.541, 5.336]` |
| Vendi Score (↑) | `7.237 ± 0.179` | `6.073 ± 0.986` | `+1.164` | `4/5` (`0` ties) | `1.1917×` | `0.1250` / `0.0625` | `[-0.175, 2.503]` |
| Archive KoLeo (↑) | `-1.1850 ± 0.0500` | `-1.2138 ± 0.0427` | `+0.0288` | `3/5` (`0` ties) | `0.9763×` | `0.4375` / `0.2188` | `[-0.0709, 0.1286]` |
| Semantic Entropy (↑) | `3.1221 ± 0.2319` | `2.5069 ± 0.3861` | `+0.6151` | `5/5` (`0` ties) | `1.2454×` | `0.0625` / `0.0312` | `[-0.0244, 1.2547]` |
| Lag-10 Revisit (↓) | `0.01131 ± 0.00421` | `0.04190 ± 0.01607` | `-0.03060` | `5/5` (`0` ties) | `0.2699×` | `0.0625` / `0.0312` | `[-0.04891, -0.01228]` |
| Mean V_EoT (↓) | `0.04740 ± 0.00223` | `0.04327 ± 0.00483` | `+0.00413` | `1/5` (`0` ties) | `1.0953×` | `0.1250` / `0.9688` | `[-0.00116, 0.00941]` |
| Occupied Niches (↑) | `40.00 ± 5.39` | `38.20 ± 12.30` | `+1.80` | `3/5` (`0` ties) | `1.0471×` | `0.8750` / `0.4375` | `[-16.67, 20.27]` |
| Max u_detail (↑) | `0.9531 ± 0.0068` | `0.9470 ± 0.0200` | `+0.0061` | `4/5` (`0` ties) | `1.0064×` | `0.4375` / `0.2188` | `[-0.0143, 0.0265]` |
| Top-8 u_detail (↑) | `0.9321 ± 0.0078` | `0.9304 ± 0.0203` | `+0.0017` | `2/5` (`0` ties) | `1.0018×` | `0.7500` / `0.3750` | `[-0.0174, 0.0208]` |
| Winner KoLeo (↑) | `-3.3910 ± 0.2640` | `-2.9906 ± 0.2340` | `-0.4004` | `0/5` (`0` ties) | `1.1339×` | `0.0625` / `1.0000` | `[-0.6149, -0.1860]` |
| Winner RBF eRank (↑) | `22.781 ± 1.204` | `17.824 ± 2.926` | `+4.957` | `5/5` (`0` ties) | `1.2781×` | `0.0625` / `0.0312` | `[0.540, 9.375]` |

### `full_frozen_batchbald` vs. `whitened_asal_knn` (Whitened ASAL k-NN)

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.321 ± 3.265` | `24.541 ± 3.671` | `-0.220` | `3/5` (`0` ties) | `0.9910×` | `0.9375` / `0.5625` | `[-5.737, 5.296]` |
| RBF Gram eRank (↑) | `13.754 ± 0.876` | `13.073 ± 1.129` | `+0.681` | `4/5` (`0` ties) | `1.0521×` | `0.1875` / `0.0938` | `[-0.502, 1.863]` |
| Vendi Score (↑) | `7.237 ± 0.179` | `6.733 ± 0.455` | `+0.504` | `5/5` (`0` ties) | `1.0749×` | `0.0625` / `0.0312` | `[-0.072, 1.079]` |
| Archive KoLeo (↑) | `-1.1850 ± 0.0500` | `-1.1421 ± 0.0960` | `-0.0429` | `1/5` (`0` ties) | `1.0375×` | `0.1875` / `0.9375` | `[-0.1162, 0.0305]` |
| Semantic Entropy (↑) | `3.1221 ± 0.2319` | `2.9655 ± 0.2728` | `+0.1565` | `4/5` (`0` ties) | `1.0528×` | `0.3750` / `0.1875` | `[-0.2685, 0.5815]` |
| Lag-10 Revisit (↓) | `0.01131 ± 0.00421` | `0.02119 ± 0.01159` | `-0.00988` | `3/5` (`0` ties) | `0.5337×` | `0.2500` / `0.1250` | `[-0.02773, 0.00797]` |
| Mean V_EoT (↓) | `0.04740 ± 0.00223` | `0.06275 ± 0.00328` | `-0.01536` | `5/5` (`0` ties) | `0.7553×` | `0.0625` / `0.0312` | `[-0.01846, -0.01225]` |
| Occupied Niches (↑) | `40.00 ± 5.39` | `38.80 ± 2.17` | `+1.20` | `3/5` (`1` ties) | `1.0309×` | `0.6250` / `0.3125` | `[-5.90, 8.30]` |
| Max u_detail (↑) | `0.9531 ± 0.0068` | `0.9631 ± 0.0100` | `-0.0101` | `0/5` (`0` ties) | `0.9896×` | `0.0625` / `1.0000` | `[-0.0207, 0.0006]` |
| Top-8 u_detail (↑) | `0.9321 ± 0.0078` | `0.9455 ± 0.0103` | `-0.0134` | `0/5` (`0` ties) | `0.9858×` | `0.0625` / `1.0000` | `[-0.0239, -0.0029]` |
| Winner KoLeo (↑) | `-3.3910 ± 0.2640` | `-5.1598 ± 0.3248` | `+1.7688` | `5/5` (`0` ties) | `0.6572×` | `0.0625` / `0.0312` | `[1.2376, 2.3001]` |
| Winner RBF eRank (↑) | `22.781 ± 1.204` | `20.750 ± 1.038` | `+2.031` | `5/5` (`0` ties) | `1.0979×` | `0.0625` / `0.0312` | `[0.570, 3.492]` |

### `full_frozen_batchbald` vs. `llm_as_judge` (LLM-as-Judge (Rubric))

| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`Full - Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archive eRank (↑) | `24.321 ± 3.265` | `14.075 ± 3.244` | `+10.245` | `5/5` (`0` ties) | `1.7279×` | `0.0625` / `0.0312` | `[6.811, 13.679]` |
| RBF Gram eRank (↑) | `13.754 ± 0.876` | `7.845 ± 1.172` | `+5.909` | `5/5` (`0` ties) | `1.7531×` | `0.0625` / `0.0312` | `[4.858, 6.959]` |
| Vendi Score (↑) | `7.237 ± 0.179` | `4.501 ± 0.543` | `+2.736` | `5/5` (`0` ties) | `1.6077×` | `0.0625` / `0.0312` | `[2.092, 3.379]` |
| Archive KoLeo (↑) | `-1.1850 ± 0.0500` | `-1.4610 ± 0.0901` | `+0.2760` | `5/5` (`0` ties) | `0.8111×` | `0.0625` / `0.0312` | `[0.1724, 0.3796]` |
| Semantic Entropy (↑) | `3.1221 ± 0.2319` | `2.0031 ± 0.3023` | `+1.1190` | `5/5` (`0` ties) | `1.5586×` | `0.0625` / `0.0312` | `[0.7790, 1.4590]` |
| Lag-10 Revisit (↓) | `0.01131 ± 0.00421` | `0.66643 ± 0.20739` | `-0.65512` | `5/5` (`0` ties) | `0.0170×` | `0.0625` / `0.0312` | `[-0.91616, -0.39408]` |
| Mean V_EoT (↓) | `0.04740 ± 0.00223` | `0.05154 ± 0.00504` | `-0.00414` | `4/5` (`0` ties) | `0.9197×` | `0.1875` / `0.0938` | `[-0.00927, 0.00098]` |
| Occupied Niches (↑) | `40.00 ± 5.39` | `27.00 ± 5.24` | `+13.00` | `5/5` (`0` ties) | `1.4815×` | `0.0625` / `0.0312` | `[5.50, 20.50]` |
| Max u_detail (↑) | `0.9531 ± 0.0068` | `0.9575 ± 0.0079` | `-0.0044` | `2/5` (`0` ties) | `0.9954×` | `0.3750` / `0.8438` | `[-0.0163, 0.0075]` |
| Top-8 u_detail (↑) | `0.9321 ± 0.0078` | `0.9330 ± 0.0127` | `-0.0009` | `3/5` (`0` ties) | `0.9990×` | `0.9375` / `0.5625` | `[-0.0134, 0.0116]` |
| Winner KoLeo (↑) | `-3.3910 ± 0.2640` | `-9.5176 ± 2.2384` | `+6.1266` | `5/5` (`0` ties) | `0.3563×` | `0.0625` / `0.0312` | `[3.3345, 8.9187]` |
| Winner RBF eRank (↑) | `22.781 ± 1.204` | `4.985 ± 2.538` | `+17.796` | `5/5` (`0` ties) | `4.5700×` | `0.0625` / `0.0312` | `[14.441, 21.152]` |

---

## 3. Brutally Honest Hypothesis H1 / Phase 2 Go/No-Go Verdict

- **Status:** **`NO-GO / PARTIAL (H1 KILL CRITERION TRIGGERED — MIXED RESULTS)`**
- **Headline:** 1/5 Phase 2 gates passed, but 1 hard H1 kill criterion(a) fired (strictly per 00_MASTER_RESEARCH_PLAN.md §5.3; report all raw numbers and mechanistic divergence candidly).

### Gate-by-Gate Audit (`00_MASTER_RESEARCH_PLAN.md` §5.2–5.3)
- G1 (Lag-10 Revisit < 0.01 on 5/5): passed=False (1/5 seeds < 0.01; mean=0.01131, max=0.01548).
- G2 (Beats Raw Unwhitened on KoLeo & Gram eRank >= 4/5): passed=False (Archive KoLeo 1/5, RBF Gram eRank 0/5, Cov eRank 2/5; Winner KoLeo 5/5, Winner RBF eRank 0/5).
- G3 (Beats Online-Whitened on KoLeo & Gram eRank >= 4/5): passed=False (Archive KoLeo 3/5, RBF Gram eRank 4/5, Lag-10 Revisit 5/5; Online>=Frozen on both=0/5; Winner KoLeo 0/5).
- G4 (Beats ASAL k-NN on KoLeo & EoT Jitter V_EoT >= 4/5): passed=False (Archive KoLeo 1/5, Winner V_EoT 5/5, Archive V_EoT 5/5; Winner KoLeo 5/5).
- G5 (Beats LLM-as-Judge anti-stalling >= 4/5): passed=True (Archive KoLeo 5/5, RBF Gram eRank 5/5, Vendi 5/5, Lag-10 Revisit 5/5, Niches 5/5).

### Kill-Criterion Checks Fired
- **TRIGGERED:** Kill check (H1 vs Raw Unwhitened): KoLeo wins=1/5, RBF Gram eRank wins=0/5, Cov eRank wins=2/5 (required >=4/5).

### Mechanistic Diagnostics
- **Online-Whitened RFF (`online_whitened_rff`):** Executed `9.0` PCA/shrinkage refits per run (every 15 gens without transporting `Lambda_t`; per-seed refits: `[9, 9, 9, 9, 9]`).
- **LLM-as-Judge (`llm_as_judge`):** Final rolling-window log-prob rubric margin `mean ± SD = 0.8574 ± 0.1456`, final cached prompt prefix tokens per seed: `[385, 385, 321, 385, 385]`.
- **Lexicon Disjointness Screening:** Removed `33` overlapping primitives (`ctx:cavern, ctx:colony, ctx:island, ent:band, ent:barrier, ent:boundary, ent:cell, ent:draft, proc:converge, proc:convert, proc:emerge, proc:partition`, ... +21 more), retaining `337` primitives across slots `{'ENTITIES': 110, 'PROPERTIES': 73, 'PROCESSES': 63, 'RELATIONS': 42, 'CONTEXTS': 49}` with `verify_disjoint() == True`.

### Candid Mechanistic Diagnosis (Computed Dynamically)
- **Lag-10 Revisit & EoT Jitter:** `full_frozen_batchbald` Lag-10 revisit = `0.01131` vs. Raw `0.01476` (`1.31x` lower, `0/5`), Online `0.04190` (`3.71x` lower, `0/5`), ASAL k-NN `0.02119` (`1.87x` lower, `0/5`), LLM-as-Judge `0.66643` (`58.9x` lower, `0/5`). Vs. `online_whitened_rff`: Archive RBF Gram eRank `1.16x` (`0/5`), Vendi `1.19x` (`0/5`), Archive KoLeo (`0/5`). EoT jitter `V_EoT` vs. Raw: `1.41x` (`0/5`), vs. ASAL k-NN: `1.32x` (`0/5`).
- **Archive Breadth vs. `raw_unwhitened_rff`:** Winner-Trajectory KoLeo diff `+5.07` nats (`0/5`, `p_one=0.0312`), Archive RBF Gram eRank `13.75` vs `18.96` (`0/5`), Archive Vendi `7.24` vs `9.74` (`0/5`), Occupied Valid Niches `40.0` vs `59.2` (`0/5`), Archive KoLeo (`0/5`).
- **Archive vs. Winner KoLeo (`whitened_asal_knn`):** Winner KoLeo diff `+1.77` nats (`0/5`, `p_one=0.0312`), Archive KoLeo `-1.1850` vs `-1.1421` (`0/5`).

---

## 4. Sample Realized Top-5 Elite Propositions (Seed `42`)

### Full Frozen BatchBALD (`full_frozen_batchbald`)
1. **[c065_weight]** (`u_detail=0.9585`, `margin=0.9585`, `r_nat=0.000`, gen `46`, `23N/6D`): "Within a glacier, a beacon drifts near a faint, brittle magnet, without disrupting a gauge triggered by an anchor."
2. **[c053_tunnels]** (`u_detail=0.9512`, `margin=0.9512`, `r_nat=0.000`, gen `48`, `24N/6D`): "Within a glacier, a beacon drifts near an outer, ribbed magnet, without disrupting a gauge; and a cavity is triggered by a column."
3. **[c220_gigantic]** (`u_detail=0.9471`, `margin=0.9471`, `r_nat=0.000`, gen `78`, `24N/6D`): "Within a basin, a compact, sparse beacon guides an anchor, rather than a ribbed, fluid magnet igniting a faint gauge."
4. **[c032_ing]** (`u_detail=0.9452`, `margin=0.9452`, `r_nat=0.000`, gen `80`, `24N/6D`): "Within a reef, a fluted, sparse beacon guides an anchor, rather than a luminous, fluid magnet igniting a faint, ribbed gauge."
5. **[c057_formation]** (`u_detail=0.9445`, `margin=0.9445`, `r_nat=0.000`, gen `121`, `24N/6D`): "Within a glacier, a sparse ember carves a fragile, granular clamp, rather than a dense, brittle anchor."

### Raw Unwhitened RFF (`raw_unwhitened_rff`)
1. **[c065_weight]** (`u_detail=0.9583`, `margin=0.9583`, `r_nat=0.000`, gen `88`, `24N/6D`): "A helix adapts to a shallow, malleable magnet, rather than it is driven by a core with a laminar, fibrous gauge with it."
2. **[c053_tunnels]** (`u_detail=0.9529`, `margin=0.9529`, `r_nat=0.000`, gen `88`, `23N/6D`): "Within a reservoir, a helix adapts to a dormant, folded cavity, rather than it is driven by a core with a laminar, fibrous magnet with a lattice."
3. **[c020_tissues]** (`u_detail=0.9434`, `margin=0.9434`, `r_nat=0.000`, gen `95`, `24N/6D`): "Within a reservoir, a helix adapts to a dormant, asymmetric magnet, rather than it is driven by a core with a laminar, fibrous gauge with a conductive artery."
4. **[c237_Bala]** (`u_detail=0.9397`, `margin=0.9397`, `r_nat=0.000`, gen `88`, `24N/6D`): "Within a reservoir, a helix adapts to a dormant, asymmetric magnet, rather than it is driven by a core with a laminar, fibrous gauge."
5. **[c025_intact]** (`u_detail=0.9396`, `margin=0.9397`, `r_nat=0.000`, gen `98`, `23N/6D`): "Within a reef, a chord persists near a radial, asymmetric magnet, rather than it isolates a core with it."

### Online-Whitened RFF (`online_whitened_rff`)
1. **[c032_ing]** (`u_detail=0.9466`, `margin=0.9466`, `r_nat=0.000`, gen `63`, `23N/6D`): "Within a glacier, a mobile chisel adapts to a buffer, rather than it transforming into a compass."
2. **[c065_weight]** (`u_detail=0.9447`, `margin=0.9447`, `r_nat=0.000`, gen `114`, `23N/6D`): "Within a kiln, a filament crystallizes near an axle with a brittle, periodic magnet with an inert cavity, so that a fulcrum persists near a dormant, laminar crust."
3. **[c049_agriculture]** (`u_detail=0.9441`, `margin=0.9441`, `r_nat=0.000`, gen `130`, `23N/6D`): "Within an orchard, a mobile blade flows through it, rather than a rigid, slender magnet adapting to it; and it transforms into a current."
4. **[c057_formation]** (`u_detail=0.9363`, `margin=0.9363`, `r_nat=0.000`, gen `111`, `23N/6D`): "Within a glacier, a beveled prism adapts to a crystal, rather than it transforming into a needle."
5. **[c140_Bres]** (`u_detail=0.9243`, `margin=0.9243`, `r_nat=0.000`, gen `51`, `24N/6D`): "Within a kiln, a crust adapts to an ember, rather than it competing with a compass."

### Whitened ASAL k-NN (`whitened_asal_knn`)
1. **[c065_weight]** (`u_detail=0.9593`, `margin=0.9593`, `r_nat=0.000`, gen `101`, `23N/6D`): "Within a glacier, a beacon is triggered by a magnet, rather than it guiding itself."
2. **[c057_formation]** (`u_detail=0.9498`, `margin=0.9498`, `r_nat=0.000`, gen `102`, `23N/6D`): "Within a glacier, a beacon is triggered by a periodic, dormant magnet."
3. **[c053_tunnels]** (`u_detail=0.9461`, `margin=0.9461`, `r_nat=0.000`, gen `100`, `24N/6D`): "Within a glacier, an etched beacon is triggered by a magnet, rather than it is linked with a cavity with a fulcrum."
4. **[c032_ing]** (`u_detail=0.9448`, `margin=0.9450`, `r_nat=0.000`, gen `96`, `23N/6D`): "Within a glacier, a ductile magnet is triggered by a serrated, faceted gauge, rather than a grain ignites a cavity with a helix."
5. **[c013_emails]** (`u_detail=0.9444`, `margin=0.9444`, `r_nat=0.000`, gen `108`, `24N/6D`): "Within a citadel, a beacon is triggered by a magnet, rather than it igniting itself; and it attenuates a gear."

### LLM-as-Judge (Rubric) (`llm_as_judge`)
1. **[c065_weight]** (`u_detail=0.9524`, `margin=0.9524`, `r_nat=0.000`, gen `75`, `19N/5D`): "Within a fjord, a fine, serrated eddy redirects a blade, so that a faint, malleable anchor adapts to an angular, folded magnet."
2. **[c032_ing]** (`u_detail=0.9474`, `margin=0.9474`, `r_nat=0.000`, gen `35`, `20N/5D`): "Within a fjord, a delicate, serrated eddy redirects a beam, so that a mobile, faceted anchor adapts to an angular, folded magnet; and a bracket constrains a flux."
3. **[c172_barriers]** (`u_detail=0.9372`, `margin=0.9372`, `r_nat=0.000`, gen `84`, `24N/6D`): "Within a reservoir, an abrupt, malleable baffle isolates an agile, steep cluster, while a modular, concentric cylinder binds a matrix, whereas a magnet flows through a cam."
4. **[c164_units]** (`u_detail=0.9340`, `margin=0.9340`, `r_nat=0.000`, gen `124`, `24N/6D`): "Within a reservoir, a flexible, ductile chord isolates a resonant, inner cluster, while a radial, pliant magnet binds a matrix."
5. **[c057_formation]** (`u_detail=0.9320`, `margin=0.9320`, `r_nat=0.000`, gen `69`, `23N/5D`): "Within a reservoir, an abrupt, malleable eddy isolates a cluster, while a fragile, concentric cylinder stabilizes a matrix, whereas it flows through a cone."

---

## 5. Artifacts (Repo-Relative POSIX Paths, Zero Privacy Leaks)
- Config: `llm_efe_picbreeder/configs/phase2_observer_ablation.yaml`
- Summary JSON: `llm_efe_picbreeder/outputs/phase2_observer/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase2_observer/summary.csv`
- Publication Figure: `llm_efe_picbreeder/outputs/phase2_observer/figures/phase2_observer_ablation.png`
- Per-Run Checkpoints: `llm_efe_picbreeder/outputs/phase2_observer/runs/`

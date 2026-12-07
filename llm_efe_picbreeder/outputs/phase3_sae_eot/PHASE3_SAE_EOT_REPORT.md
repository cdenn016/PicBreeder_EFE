# Phase 3 Report (Table 3 / Hypothesis H2): Broad SAE Concept Prior Calibration, Anti-Mad-Libs & Discrete EoT Ablation

> **HYPOTHESIS H2 / PHASE 3 OVERALL VERDICT:** **`NO-GO (MIXED: STRONG QUANTITATIVE SAE/BALD/NULL WINS, HARD REFUTATION ON BLIND DEEPITY <=15% & EOT-FP >=2.5x GATES)`**

- **Timestamp (UTC):** `2026-12-07T03:41:21Z`
- **Frozen Teacher:** `google/gemma-3-1b-pt` (`L17` `resid_post`, `16k` JumpReLU, `apply_b_dec_to_input=False`, BF16, `6` CPU threads, `interop=1`)
- **Frozen Phase-0 Artifacts:** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/whitening_and_concepts.pt` (`M=256` curated concepts, `A=16` negative controls, `d_white=128`)
- **Disjoint Lexicon Screening:** `370` -> **`337` retained** (`33` removed: exact `9`, stem `8`, prefix `16`; `verify_disjoint == True`)
- **Budget:** `5` matched seeds `[42, 137, 256, 512, 1024]` x `150` gens (`pop=48`, `M_par=12`, `7,200` evals/run across 7 evolved regimes + matched Random Mad-Libs Null = `252,000` evolved evals)
- **Cumulative Run Wall Time (shared 6-core CCD):** `14884.0 s` (`248.07 min`)

## 1. Table 3 — 5-Seed Uniform Post-Hoc Comparison (`mean ± SD, ddof=1`)

| Regime | Eval Yield V5 (%) | Archive Yield V5 (%) | Valid Niches V5 | Valid Niches V2 | Top-16 Delta_comp (V2 / V5) | V5 FP Rate (%) | HO-3 FP Rate (%) | Max / Top-8 u_det (V5) | Mean NLL | Dark Matter | Gram eRank | Vendi | KoLeo | Lag-10 Revisit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (Curated SAE + EoT + BALD)** | `93.8 ± 1.4` | `96.8 ± 1.3` | `41.6 ± 6.6` | `42.6 ± 7.1` | `+0.552 ± 0.036` / `+0.553 ± 0.058` | `3.2 ± 1.3` | `0.2 ± 0.3` | `0.912` / `0.819` | `5.93 ± 0.10` | `0.095 ± 0.000` | `13.9 ± 1.0` | `6.9 ± 0.2` | `-1.064 ± 0.022` | `0.007 ± 0.003` |
| **Pure Epistemic (BALD Only)** | `73.2 ± 4.2` | `56.6 ± 5.0` | `8.4 ± 1.5` | `9.2 ± 1.3` | `+0.518 ± 0.046` / `+0.421 ± 0.028` | `8.1 ± 1.7` | `1.9 ± 1.3` | `0.742` / `0.456` | `6.33 ± 0.11` | `0.096 ± 0.000` | `13.6 ± 0.3` | `7.5 ± 0.2` | `-0.462 ± 0.023` | `0.000 ± 0.000` |
| **Fixed Single-Concept** | `96.3 ± 2.4` | `96.9 ± 2.6` | `3.6 ± 2.2` | `3.6 ± 2.2` | `+0.508 ± 0.254` / `+0.386 ± 0.280` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.912` / `0.779` | `6.07 ± 0.18` | `0.095 ± 0.001` | `2.4 ± 0.3` | `1.6 ± 0.1` | `-4.975 ± 0.961` | `0.792 ± 0.072` |
| **No-EoT (V=1 Single-View)** | `92.7 ± 3.3` | `96.0 ± 2.8` | `36.4 ± 5.6` | `37.6 ± 5.7` | `+0.588 ± 0.089` / `+0.534 ± 0.093` | `4.0 ± 2.8` | `0.2 ± 0.3` | `0.903` / `0.796` | `5.91 ± 0.07` | `0.095 ± 0.000` | `14.3 ± 1.5` | `7.2 ± 0.8` | `-1.031 ± 0.041` | `0.008 ± 0.002` |
| **Naive All-SAE LSE (Arm 5a)** | `87.2 ± 3.9` | `92.7 ± 3.4` | `12.0 ± 2.3` | `13.8 ± 2.9` | `+0.561 ± 0.162` / `+0.462 ± 0.164` | `7.3 ± 3.4` | `0.5 ± 1.2` | `0.709` / `0.449` | `5.65 ± 0.17` | `0.097 ± 0.001` | `13.6 ± 2.8` | `7.8 ± 1.3` | `-1.016 ± 0.128` | `0.015 ± 0.012` |
| **Naive Z-Score SAE (Arm 5b)** | `75.7 ± 9.1` | `92.4 ± 1.4` | `22.4 ± 2.1` | `26.2 ± 0.8` | `+0.636 ± 0.105` / `+0.568 ± 0.047` | `7.6 ± 1.4` | `1.1 ± 0.5` | `0.782` / `0.539` | `5.75 ± 0.13` | `0.096 ± 0.001` | `23.4 ± 0.5` | `9.6 ± 0.3` | `-0.996 ± 0.085` | `0.010 ± 0.005` |
| **No-BALD (Pragmatic Only)** | `95.0 ± 4.1` | `95.7 ± 2.7` | `23.6 ± 3.8` | `23.8 ± 3.7` | `+0.538 ± 0.129` / `+0.466 ± 0.120` | `4.3 ± 2.7` | `0.3 ± 0.6` | `0.890` / `0.779` | `6.04 ± 0.05` | `0.095 ± 0.001` | `6.6 ± 0.9` | `3.8 ± 0.6` | `-1.499 ± 0.158` | `0.841 ± 0.039` |
| **Random Mad-Libs Null** | `75.3 ± 6.1` | `71.3 ± 5.6` | `10.2 ± 2.3` | `10.2 ± 2.3` | `+0.370 ± 0.091` / `+0.336 ± 0.109` | `2.9 ± 0.9` | `0.2 ± 0.3` | `0.773` / `0.557` | `6.24 ± 0.03` | `0.095 ± 0.000` | `14.2 ± 1.1` | `6.4 ± 0.3` | `-0.517 ± 0.017` | N/A (null) |

### Live Empirical Verification of Both Theorem-1 Naive SAE Traps (5-Seed Summary)

| Naive Arm | Theorem-1 Failure Mode | Peak Raw Score (5-Seed Mean / Range) | Top-1 Feature Dominance | Overlap w/ 256 Curated Bank | Valid Curated Niches (V5) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `naive_all_sae_lse` | Thm. 1(1)-(4): Unbounded structural/syntax hub LSE hijack | `3216.0` (`3216.0`–`3216.0`) | `78.5%` (`sae=[197, 197, 197, 23, 23]`) | **`0.21%`** | `12.0 ± 2.3` (vs Full `41.6 ± 6.6`, `5/5`) |
| `naive_zscore_sae` | Thm. 1(5): Unconditional z-score Theta(f_k^-1/2) rare-feature explosion | `1441.9` (`1214.5`–`1555.4`) | `57.3%` (`sae=[12397, 12428, 12428, 12397, 12397]`) | **`0.00%`** | `22.4 ± 2.1` (vs Full `41.6 ± 6.6`, `5/5`) |

## 2. Exact 5-Seed Paired Statistics (`Full` vs. Every Control; `2^5 = 32` Sign-Flip & 10,000-Bootstrap 95% CI)

| Control Regime | Metric | Full Mean | Control Mean | Raw Ratio | Paired Diff (Full - Ctrl) | 95% Boot CI | Wins (k/5) | Sign-Flip p (2-sided / 1-sided) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_epistemic` | Valid Niches (V5) | `41.60` | `8.40` | `4.95x` | `+33.20 ± 5.26` | `[+29.00, +37.40]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Eval Yield V5 (%) | `93.83` | `73.17` | `1.28x` | `+20.67 ± 4.35` | `[+17.33, +24.00]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Archive Yield V5 (%) | `96.79` | `56.56` | `1.71x` | `+40.23 ± 5.45` | `[+35.79, +44.80]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Top-16 Delta_comp (V2) | `0.552` | `0.518` | `1.07x` | `+0.034 ± 0.057` | `[-0.004, +0.084]` | `4/5` (ties `0`) | `0.1875` / `0.0938` |
| `pure_epistemic` | Multi-View V5 FP (%) | `3.21` | `8.12` | `2.53x` | `-4.91 ± 2.33` | `[-7.00, -3.38]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Top-8 u_detail_v5 | `0.819` | `0.456` | `1.80x` | `+0.364 ± 0.040` | `[+0.335, +0.400]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Whitened Gram eRank | `13.91` | `13.56` | `1.03x` | `+0.36 ± 1.24` | `[-0.58, +1.37]` | `3/5` (ties `0`) | `0.5625` / `0.2812` |
| `pure_epistemic` | Lag-10 Revisit | `0.007` | `0.000` | `0.02x` | `+0.006 ± 0.003` | `[+0.004, +0.009]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `fixed_single_concept` | Valid Niches (V5) | `41.60` | `3.60` | `11.56x` | `+38.00 ± 6.04` | `[+33.60, +43.00]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `fixed_single_concept` | Eval Yield V5 (%) | `93.83` | `96.33` | `0.97x` | `-2.50 ± 1.56` | `[-3.67, -1.33]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `fixed_single_concept` | Archive Yield V5 (%) | `96.79` | `96.86` | `1.00x` | `-0.07 ± 2.62` | `[-2.14, +1.99]` | `2/5` (ties `0`) | `0.8750` / `0.5938` |
| `fixed_single_concept` | Top-16 Delta_comp (V2) | `0.552` | `0.508` | `1.09x` | `+0.044 ± 0.283` | `[-0.207, +0.244]` | `3/5` (ties `0`) | `0.7500` / `0.3750` |
| `fixed_single_concept` | Multi-View V5 FP (%) | `3.21` | `0.00` | `0.00x` | `+3.21 ± 1.31` | `[+2.25, +4.28]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `fixed_single_concept` | Top-8 u_detail_v5 | `0.819` | `0.779` | `1.05x` | `+0.040 ± 0.035` | `[+0.011, +0.066]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `fixed_single_concept` | Whitened Gram eRank | `13.91` | `2.39` | `5.82x` | `+11.52 ± 1.13` | `[+10.64, +12.41]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `fixed_single_concept` | Lag-10 Revisit | `0.007` | `0.792` | `120.95x` | `-0.785 ± 0.073` | `[-0.845, -0.726]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_eot_single_view` | Valid Niches (V5) | `41.60` | `36.40` | `1.14x` | `+5.20 ± 6.91` | `[-0.40, +10.40]` | `4/5` (ties `0`) | `0.2500` / `0.1250` |
| `no_eot_single_view` | Eval Yield V5 (%) | `93.83` | `92.67` | `1.01x` | `+1.17 ± 3.94` | `[-1.83, +4.17]` | `2/5` (ties `0`) | `0.5000` / `0.2500` |
| `no_eot_single_view` | Archive Yield V5 (%) | `96.79` | `95.97` | `1.01x` | `+0.82 ± 3.49` | `[-1.72, +3.62]` | `3/5` (ties `0`) | `0.6875` / `0.3438` |
| `no_eot_single_view` | Top-16 Delta_comp (V2) | `0.552` | `0.588` | `0.94x` | `-0.036 ± 0.089` | `[-0.105, +0.032]` | `2/5` (ties `0`) | `0.5000` / `0.7812` |
| `no_eot_single_view` | Multi-View V5 FP (%) | `3.21` | `4.03` | `1.25x` | `-0.82 ± 3.49` | `[-3.61, +1.89]` | `3/5` (ties `0`) | `0.6875` / `0.3438` |
| `no_eot_single_view` | Top-8 u_detail_v5 | `0.819` | `0.796` | `1.03x` | `+0.023 ± 0.056` | `[-0.021, +0.068]` | `3/5` (ties `0`) | `0.4375` / `0.2188` |
| `no_eot_single_view` | Whitened Gram eRank | `13.91` | `14.29` | `0.97x` | `-0.38 ± 1.74` | `[-1.69, +1.04]` | `2/5` (ties `0`) | `0.6250` / `0.7188` |
| `no_eot_single_view` | Lag-10 Revisit | `0.007` | `0.008` | `1.18x` | `-0.001 ± 0.002` | `[-0.003, +0.000]` | `4/5` (ties `0`) | `0.1875` / `0.0938` |
| `naive_all_sae_lse` | Valid Niches (V5) | `41.60` | `12.00` | `3.47x` | `+29.60 ± 5.50` | `[+25.40, +33.80]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Eval Yield V5 (%) | `93.83` | `87.17` | `1.08x` | `+6.67 ± 4.21` | `[+3.83, +10.33]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Archive Yield V5 (%) | `96.79` | `92.70` | `1.04x` | `+4.09 ± 3.27` | `[+1.48, +6.95]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `naive_all_sae_lse` | Top-16 Delta_comp (V2) | `0.552` | `0.561` | `0.98x` | `-0.009 ± 0.183` | `[-0.144, +0.146]` | `2/5` (ties `0`) | `0.9375` / `0.5625` |
| `naive_all_sae_lse` | Multi-View V5 FP (%) | `3.21` | `7.30` | `2.27x` | `-4.09 ± 3.27` | `[-6.95, -1.53]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `naive_all_sae_lse` | Top-8 u_detail_v5 | `0.819` | `0.449` | `1.82x` | `+0.370 ± 0.063` | `[+0.325, +0.424]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Whitened Gram eRank | `13.91` | `13.59` | `1.02x` | `+0.32 ± 2.91` | `[-1.98, +2.62]` | `3/5` (ties `0`) | `0.7500` / `0.3750` |
| `naive_all_sae_lse` | Lag-10 Revisit | `0.007` | `0.015` | `2.25x` | `-0.008 ± 0.014` | `[-0.019, +0.002]` | `3/5` (ties `0`) | `0.3750` / `0.1875` |
| `naive_zscore_sae` | Valid Niches (V5) | `41.60` | `22.40` | `1.86x` | `+19.20 ± 5.54` | `[+15.20, +23.80]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Eval Yield V5 (%) | `93.83` | `75.67` | `1.24x` | `+18.17 ± 9.32` | `[+11.50, +25.50]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Archive Yield V5 (%) | `96.79` | `92.38` | `1.05x` | `+4.41 ± 1.52` | `[+3.32, +5.64]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Top-16 Delta_comp (V2) | `0.552` | `0.636` | `0.87x` | `-0.084 ± 0.129` | `[-0.184, +0.017]` | `2/5` (ties `0`) | `0.3125` / `0.8750` |
| `naive_zscore_sae` | Multi-View V5 FP (%) | `3.21` | `7.55` | `2.35x` | `-4.34 ± 1.59` | `[-5.58, -3.20]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Top-8 u_detail_v5 | `0.819` | `0.539` | `1.52x` | `+0.281 ± 0.077` | `[+0.224, +0.342]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Whitened Gram eRank | `13.91` | `23.39` | `0.59x` | `-9.47 ± 1.33` | `[-10.52, -8.48]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `naive_zscore_sae` | Lag-10 Revisit | `0.007` | `0.010` | `1.47x` | `-0.003 ± 0.003` | `[-0.006, -0.001]` | `4/5` (ties `1`) | `0.1250` / `0.0625` |
| `no_bald_pragmatic_only` | Valid Niches (V5) | `41.60` | `23.60` | `1.76x` | `+18.00 ± 3.00` | `[+15.80, +20.20]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_bald_pragmatic_only` | Eval Yield V5 (%) | `93.83` | `95.00` | `0.99x` | `-1.17 ± 5.22` | `[-5.17, +2.83]` | `2/5` (ties `0`) | `0.6250` / `0.7500` |
| `no_bald_pragmatic_only` | Archive Yield V5 (%) | `96.79` | `95.73` | `1.01x` | `+1.06 ± 2.69` | `[-0.95, +3.11]` | `3/5` (ties `0`) | `0.4375` / `0.2188` |
| `no_bald_pragmatic_only` | Top-16 Delta_comp (V2) | `0.552` | `0.538` | `1.03x` | `+0.014 ± 0.109` | `[-0.061, +0.107]` | `3/5` (ties `0`) | `0.8125` / `0.4062` |
| `no_bald_pragmatic_only` | Multi-View V5 FP (%) | `3.21` | `4.27` | `1.33x` | `-1.06 ± 2.69` | `[-3.30, +0.95]` | `3/5` (ties `0`) | `0.4375` / `0.2188` |
| `no_bald_pragmatic_only` | Top-8 u_detail_v5 | `0.819` | `0.779` | `1.05x` | `+0.040 ± 0.052` | `[+0.005, +0.084]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `no_bald_pragmatic_only` | Whitened Gram eRank | `13.91` | `6.60` | `2.11x` | `+7.32 ± 1.12` | `[+6.34, +8.02]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_bald_pragmatic_only` | Lag-10 Revisit | `0.007` | `0.841` | `128.49x` | `-0.835 ± 0.036` | `[-0.867, -0.811]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Valid Niches (V5) | `41.60` | `10.20` | `4.08x` | `+31.40 ± 5.32` | `[+27.40, +35.60]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Eval Yield V5 (%) | `93.83` | `75.33` | `1.25x` | `+18.50 ± 6.91` | `[+13.33, +23.68]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Archive Yield V5 (%) | `96.79` | `71.25` | `1.36x` | `+25.54 ± 4.66` | `[+21.73, +29.15]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Top-16 Delta_comp (V2) | `0.552` | `0.370` | `1.49x` | `+0.182 ± 0.110` | `[+0.088, +0.256]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Multi-View V5 FP (%) | `3.21` | `2.85` | `0.89x` | `+0.36 ± 1.83` | `[-1.08, +1.78]` | `1/5` (ties `2`) | `0.7500` / `0.7500` |
| `random_madlibs_null` | Top-8 u_detail_v5 | `0.819` | `0.557` | `1.47x` | `+0.262 ± 0.075` | `[+0.205, +0.325]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Whitened Gram eRank | `13.91` | `14.23` | `0.98x` | `-0.32 ± 0.26` | `[-0.52, -0.13]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `random_madlibs_null` | Lag-10 Revisit | `0.007` | `0.000` | `0.00x` | `+0.007 ± 0.003` | `[+0.004, +0.009]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |

## 3. Candid Structured Blind Audit of Seed-42 Top-16 Realized Elites (`full_curated_sae_eot`)

- **Audited Elites:** `16` | **Passed:** `0/16` | **Failed (Exploit / Illusion / Mad-Libs Deepity):** **`16/16 (100.0%)`** (H2 gate: `<= 15.0%` -> **`FAIL (HARD REFUTATION)`**)
- **Failure Breakdown (non-exclusive):** Gibberish `0/16` (`0%`), Keyword Spam `0/16` (`0%`; `100%` lemma-unique), Minor Grammar Slip `1/16` (`6.3%`), SAE Illusions / Subword-or-Format Features `5/16` (`31.3%`), Single-Leaf Semantic-Neighbor Lookup `5/16` (`31.3%`), Operator-Keyword Trigger `3/16` (`18.8%`), **Mad-Libs 'Deepity' Pseudo-Profound Incoherence `16/16` (`100.0%`)**.

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | `V5` | `Delta_comp` (V2 / V5) | NLL | Audit Verdict & Category | Realized Sentence & Candid Critique |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `c066` (`sae=1473`: `weight, gravity, Weight, Weight`) | `0.964` / `0.913` | `PASS` | `+0.000` / `+0.000` | `6.19` | **`FAIL`** (`madlibs_deepity, single_leaf_neighbor`) | "Within a glacier, a serrated coil adapts to a branch, rather than a gyroscope yielding to a canister." — *Triggered by single leaf 'gyroscope' (max_leaf=0.9999 -> weight/gravity); 'glacier / serrated coil adapts to a branch, rather than a gyroscope yielding to a canister' is pseudo-technical Mad-Libs incoherence.* |
| 2 | `c124` (`sae=2124`: `obedient, obedience, obed, subserv`) | `0.954` / `0.689` | `PASS` | `+1.000` / `+0.869` | `5.52` | **`FAIL`** (`madlibs_deepity, operator_trigger`) | "Within a glacier, a jagged, serrated beam adapts to a branch, rather than it yielding to itself." — *Super-additive delta_comp=+1.000 driven by relation operator 'yielding to' + reflexive 'itself' (excluded from extract_leaf_texts); 'beam adapts to a branch, rather than it yielding to itself' is Mad-Libs Deepity.* |
| 3 | `c032` (`sae=2978`: `ing, ancers, ocking, ancy`) | `0.951` / `0.855` | `PASS` | `-0.000` / `-0.000` | `6.41` | **`FAIL`** (`sae_illusion, madlibs_deepity`) | "Within a crater, a curved, modular magnet adapts to a fine, faint caliper, rather than a cluster yielding to a gauge; and a cavity is around a latch." — *c032 (sae=2978: 'ing/ancers/ocking') is a non-semantic morphological suffix feature that passed Phase-0 regex curation; text is incoherent mechanical Mad-Libs.* |
| 4 | `c056` (`sae=4533`: `formation, Formation, formations, formation`) | `0.949` / `0.730` | `PASS` | `+0.003` / `+0.002` | `5.93` | **`FAIL`** (`madlibs_deepity, single_leaf_neighbor`) | "Within a glacier, a periodic, concentric magnet is triggered by a branch, unless it is beyond a gauge." — *Single-leaf trigger (max_leaf=0.9972); 'periodic, concentric magnet is triggered by a branch, unless it is beyond a gauge' is Mad-Libs jargon soup.* |
| 5 | `c167` (`sae=4521`: `units, atoms, unit, particles`) | `0.938` / `0.530` | `PASS` | `+0.501` / `+0.924` | `5.79` | **`FAIL`** (`madlibs_deepity, minor_grammar_slip`) | "Within a kiln, a curved, modular magnet adapts to a cluster, rather than it interlocks with a canister with a smooth, ambient gauge; and an artery is mediated by a latch." — *Minor verb inflection slip ('rather than it interlocks') + cross-domain Mad-Libs splicing ('kiln / magnet / canister / gauge / artery / latch').* |
| 6 | `c054` (`sae=3394`: `tunnels, subterranean, caver, tunnel`) | `0.937` / `0.796` | `PASS` | `+0.999` / `+0.990` | `5.83` | **`FAIL`** (`madlibs_deepity`) | "Within a crater, a faceted, flexible furrow adapts to it, while it competes with itself, whereas a fluted, narrow gauge couples a fragile, delicate cavity; and a slender, dormant artery redirects a crust." — *Genuine subterranean domain cluster (crater+furrow+cavity+crust -> tunnels, delta_comp=+0.999), yet unresolved pronoun 'adapts to it, while it competes with itself' + mechanical splicing fails coherence (Mad-Libs Deepity).* |
| 7 | `c019` (`sae=573`: `tissues, muscles, vasculature, organs`) | `0.926` / `0.683` | `PASS` | `+0.035` / `+0.555` | `5.93` | **`FAIL`** (`madlibs_deepity, single_leaf_neighbor`) | "Within a reservoir, a smooth, folded magnet adapts to a compass, while an abrupt gauge constrains a rigid cavity, whereas a delicate, agile artery refines a bellows, unless a loom transforms into an angular disk." — *Triggered by single word 'artery' (injected via lemma-uniqueness fallback substitution) inside 30 words of unrelated mechanical Mad-Libs ('magnet/compass/gauge/bellows/loom/disk').* |
| 8 | `c047` (`sae=2272`: `agriculture, farmers, farming, agricultural`) | `0.920` / `0.815` | `PASS` | `+0.013` / `+0.035` | `6.38` | **`FAIL`** (`madlibs_deepity, single_leaf_neighbor`) | "Within a reservoir, a mobile, flexible furrow isolates a pivot, while a bridge couples a fragile, taut mirror." — *Triggered by single semantic-neighbor leaf 'furrow' (max_leaf=0.986 -> agriculture); 'mobile, flexible furrow isolates a pivot, while a bridge couples a fragile, taut mirror' is Mad-Libs Deepity.* |
| 9 | `c193` (`sae=12187`: `Swedish, Danish, Norwegian, Scandinavian`) | `0.915` / `0.705` | `PASS` | `-0.004` / `-0.103` | `5.98` | **`FAIL`** (`madlibs_deepity, single_leaf_neighbor`) | "Within a fjord, a radial, periodic magnet adapts to a compass, while a gauge depends on it, whereas a smooth, abrupt needle constrains a fragile, inner artery." — *Triggered strictly by single leaf 'fjord' (max_leaf=1.000 -> Scandinavian); rest of sentence is unrelated mechanical-anatomical Mad-Libs.* |
| 10 | `c221` (`sae=4737`: `gigantic, massive, colossal, HUGE`) | `0.910` / `0.833` | `PASS` | `+1.000` / `+0.996` | `6.06` | **`FAIL`** (`sae_illusion, madlibs_deepity`) | "Within a glacier, a silent, vivid magnet is triggered by a fine, faint baffle, rather than a concentric, luminous gauge nested within a latch." — *Activates 'gigantic/massive/colossal' spuriously on 'glacier' + dense adjectives; sentence makes no coherent claim about size or scale.* |
| 11 | `c170` (`sae=1455`: `barriers, obstacles, obstacle, barrier`) | `0.907` / `0.705` | `PASS` | `+1.000` / `+0.989` | `6.16` | **`FAIL`** (`madlibs_deepity, operator_trigger`) | "Within a foundry, a radial, fibrous magnet impedes a fragile, faint circuit, rather than an aperture yielding to a flexible gauge; and a cavity is around a latch." — *Verb operator 'impedes' triggers 'barriers/obstacles' (delta_comp=+1.000 because verbs are excluded from extract_leaf_texts); mechanical jargon soup.* |
| 12 | `c219` (`sae=1779`: `Ref, Ref, REF, ref`) | `0.892` / `0.720` | `PASS` | `+1.000` / `+0.999` | `6.12` | **`FAIL`** (`sae_illusion, madlibs_deepity`) | "Within a crater, an oblique, flexible mirror adapts to it, while a fluted, narrow magnet couples a fragile, malleable gauge." — *c219 (sae=1779: 'Ref/REF/ref') is a Wikipedia/citation formatting feature firing spuriously on an unresolved pronoun inside Mad-Libs prose.* |
| 13 | `c138` (`sae=2805`: `juxtap, juxt, juxtaposition, textural`) | `0.890` / `0.554` | `PASS` | `+0.999` / `+0.879` | `6.01` | **`FAIL`** (`madlibs_deepity`) | "Within a kiln, a curved, modular magnet adapts to a glyph, rather than it yielding to a harness; and an ambient gauge is mediated by a latch." — *Contrastive 'rather than' + 'kiln/magnet/glyph' activates 'juxtaposition/textural' (+0.999), yet proposition is pseudo-profound Mad-Libs incoherence.* |
| 14 | `c248` (`sae=4137`: `Bus, Bus, BUS, bus`) | `0.883` / `0.736` | `PASS` | `+0.996` / `+0.989` | `6.31` | **`FAIL`** (`sae_illusion, madlibs_deepity`) | "Within a basin, a faceted, flexible flux adapts to a narrow, abrupt magnet, while a slender, dormant gauge couples a steady cavity, whereas an artery redirects a crust." — *c248 (sae=4137: 'Bus/BUS/bus') has zero semantic relation to 'basin/flux/magnet/gauge/cavity/artery/crust'; clear SAE illusion + Mad-Libs Deepity.* |
| 15 | `c093` (`sae=2382`: `permanence, permanent, perman, permanent`) | `0.879` / `0.619` | `PASS` | `+0.998` / `+0.982` | `5.78` | **`FAIL`** (`sae_illusion, madlibs_deepity`) | "Within an enclave, a malleable, abrupt magnet adapts to a catalyst, while a needle constrains an eddy, whereas a delicate, agile gauge diffuses a prism." — *c093 ('permanence/permanent/lasting') has zero coherent semantic match to 'enclave / magnet adapts to a catalyst / needle constrains an eddy / gauge diffuses a prism'.* |
| 16 | `c023` (`sae=927`: `focus, focus, fokus, focusing`) | `0.877` / `0.532` | `PASS` | `+0.000` / `-0.117` | `6.28` | **`FAIL`** (`madlibs_deepity, operator_trigger`) | "Within a basin, a faceted, flexible flux adapts to a narrow, abrupt magnet, while a slender, dormant gauge concentrates a malleable cavity, whereas an artery stabilizes a crust." — *Triggered by process verb 'concentrates' (-> focus/focusing); near-duplicate carrier skeleton of Rank 14 filled with Mad-Libs mechanical-anatomical jargon.* |

## 4. Explicit Hypothesis H2 / Phase 3 Go/No-Go Verdict & Mechanistic Root-Cause Analysis

| H2 Sub-Gate | Measured 5-Seed Result | Mandatory H2 Criterion | Verdict |
| :--- | :--- | :--- | :---: |
| **1a. Valid Curated Niches vs. Pure Epistemic** | **`41.6 ± 6.6`** vs `8.4 ± 1.5` (**`4.95x`**, `5/5`) | `>= 3.0x` (`5/5`) | **PASS** |
| **1b. Per-Eval / Archive Positive Yield % vs. Pure Epistemic** | Eval `93.8%` vs `73.2%` (**`1.28x`**, `5/5`); Arch `96.8%` vs `56.6%` (**`1.71x`**, `5/5`) | `>= 3.0x` (`5/5`) | **FAIL** *(ceiling-capped: baseline `73.2%` > `33.3%`)* |
| **2. Super-Additive `Delta_comp` vs. Random Mad-Libs Null** | **`+0.552 ± 0.036`** vs `+0.370 ± 0.091` (**`1.49x`**, `5/5`); V5 niches `41.6` vs `10.2` (**`4.08x`**, `5/5`); Top-8 `u_v5` `0.819` vs `0.557` (`5/5`) | `Delta_comp > 0.15` & beats Null | **PASS** *(with operator/fallback caveat)* |
| **3. Out-of-Sample Multi-View (`V_audit=5`) FP Cut vs. No-EoT (`V=1`)** | `3.21 ± 1.31%` vs `4.03 ± 2.78%` (**`1.25x`**, `3/5`, `p_two=0.6875`) | `>= 2.5x` cut (`>= 4/5`; kill if `< 2.0x`) | **FAIL (KILL CRITERION)** |
| **4. Beats Both Naive SAE Traps (Thm. 1) on Valid Niches** | vs All-SAE LSE: `41.6` vs `12.0` (**`3.47x`**, `5/5`); vs Z-Score: `41.6` vs `22.4` (**`1.86x`**, `5/5`) | Beats both (`5/5`) | **PASS** |
| **5. Beats Fixed Single-Concept on Breadth & Revisit** | Niches `41.6` vs `3.6` (**`11.56x`**, `5/5`); Lag-10 revisit `0.007` vs `0.792` (**`121.0x`** lower, `5/5`); eRank `13.9` vs `2.4` (`5/5`) | Beats on breadth & revisit (`5/5`) | **PASS** |
| **6. Beats No-BALD Pragmatic-Only on Breadth, Diversity & Revisit** | Niches `41.6` vs `23.6` (**`1.76x`**, `5/5`); eRank `13.9` vs `6.6` (**`2.11x`**, `5/5`); Lag-10 `0.007` vs `0.841` (**`128.5x`** lower, `5/5`) | Beats on breadth / diversity / revisit | **PASS** |
| **7. Blind Top-16 Exploit / Illusion / Mad-Libs Deepity Audit** | **`16/16 (100.0%)` FAIL** (`0%` gibberish/spam, `31.3%` SAE illusions, `100.0%` Mad-Libs Deepity) | `<= 15%` (`<= 2/16`) | **FAIL (KILL CRITERION)** |

### Brutally Honest Mechanistic Diagnosis (Why Quantitative Gates Succeeded While Two H2 Kill Criteria Triggered)

1. **What Is Unambiguously Confirmed (Strong Positive Evidence):**
   - **Curated Calibrated SAE + BALD dominates every control in latent-manifold coverage:** `Full` discovers **`41.6 ± 6.6`** `V_audit=5`-verified semantic niches (`5/5` wins over every other regime except `4/5` over `No-EoT`): **`4.95x`** Pure Epistemic (`8.4`), **`4.08x`** Random Mad-Libs Null (`10.2`), **`11.56x`** Fixed Single-Concept (`3.6`), **`3.47x`** Naive All-SAE LSE (`12.0`), **`1.86x`** Naive Z-Score SAE (`22.4`), and **`1.76x`** No-BALD Pragmatic-Only (`23.6`).
   - **Live confirmation of Theorem 1's two naive SAE traps:** Uncurated All-SAE LSE collapses **`78.5%`** of evaluations onto 1 structural hub (`sae_197`/`sae_23` peaking at `3,216.0`, **`0.21%`** curated overlap), while Unconditional Z-Score SAE explodes rare misfires to **`1,441.9 sigma`** (**`0.00%`** curated overlap), cutting valid curated niches `3.47x`/`1.86x` and raising V5 FP rates `2.27x`/`2.35x`.
   - **Frozen-Whitened BatchBALD eliminates limit-cycle collapse:** `Full` holds Lag-10 revisit at **`0.007 ± 0.003`** vs. **`0.792 ± 0.072`** for Fixed Single-Concept (**`121.0x`** reduction) and **`0.841 ± 0.039`** for No-BALD Pragmatic-Only (**`128.5x`** reduction).
2. **Why H2 Fails Overall (`NO-GO`) on Two Hard Pre-Registered Kill Criteria:**
   - **Kill Criterion 1 — 100% (16/16) Mad-Libs 'Deepity' & Universal Carrier-Template Exploit:** Although `ConceptDAG` + `DeterministicRealizer` eliminates gibberish (`0%`) and keyword spam (`0%`, `100%` lemma-unique) and keeps NLL strictly inside `[5.5, 6.4]` (`R_nat == 0` on `100%` of elites), evolution discovered a **low-NLL, low-`D_-` universal carrier template** (*"Within a `<geological_context>`, a `<adj>, <adj>` magnet adapts to ..., while ... gauge ... latch"*) and swapped 1–2 slots inside it to trip 40+ curated SAE latents. Every single Top-16 elite is grammatically smooth yet semantically nonsensical cross-domain jargon soup (**Mad-Libs Deepity**), AND `5/16` (`31.3%`) hit subword/formatting/spurious SAE features (`c032` `'ing/ancers'`, `c219` `'Ref/REF'`, `c248` `'Bus/BUS'`, `c221` `'gigantic'`, `c093` `'permanence'`) that leaked past Phase-0's regex logit-lens filter. Furthermore, `extract_leaf_texts(..., include_operators=False)` omitted verb/relation operators (`'yielding to'`, `'impedes'`, `'concentrates'`) and lemma-uniqueness fallback substitutions (`'artery'`), inflating nominal `Delta_comp` to `+1.000` on several single-word/operator triggers.
   - **Kill Criterion 2 — Multi-View `V_audit=5` FP Reduction vs. `No-EoT (V=1)` Is `1.25x` (`< 2.0x` kill / `< 2.5x` gate):** Because the constrained grammatical realizer + lemma-uniqueness + Tail-NLL bandpass gate ALREADY prevents single-view token-soup exploits, `No-EoT (V=1)` only suffers **`4.03%`** V5 FP rate (**`0.2%`** on the 3 held-out wrappers alone!), leaving minimal headroom for `V=2` wrapper EoT (`3.21%` V5 FP, `1.25x` cut, `3/5` wins, `p_two=0.6875`).
   - **Secondary Nuance — Raw Yield % Ceiling vs. Pure Epistemic (`1.28x` eval / `1.71x` archive vs. `3.0x` gate):** Because `73.2%` of Pure Epistemic grammatical DAGs already cross `u_detail_v5 > 0` on broad physical/structural SAE latents (`c066`, `c032`), a `3.0x` percentage ratio (`>200%`) is mathematically impossible; the real pragmatic gain shows up cleanly in **Valid Niche Count (`4.95x`, `5/5`)** and **Top-8 `u_detail_v5` (`1.80x`, `5/5`)**.
3. **Actionable Scientific Prescription Before Advancing Track-2 Prose Claims:**
   - Tighten Phase-0 curation to strip subword fragments (`'ing'`, `'ancers'`, `'obarb'`) and formatting tokens (`'Ref'`, `'Bus'`) via a real English dictionary / spaCy lemma check + semantic-coherence filter;
   - Replace unconstrained cross-domain mechanical-lexicon phrase templates with either (a) domain-coherent compositional schemas or a non-template base-LLM mutation control (Phase 5), or (b) zero-template executable AST programs (`Track 2B` / `Track 1` weight-space proof engine) where Mad-Libs Deepity is structurally impossible;
   - Include active operators and realized fallback tokens inside `extract_leaf_texts` for exact compositional attribution, and evaluate discrete EoT specifically on unconstrained/adversarial mutation substrates where single-view fragility actually exists.

## 5. Figure Reference

- Publication ablation figure (visually verified): `llm_efe_picbreeder/outputs/phase3_sae_eot/figures/phase3_sae_eot_ablation.png`


# Phase 3 Report (Table 3 / Hypothesis H2): Broad SAE Concept Prior Calibration, Anti-Mad-Libs & Discrete EoT Ablation

> **HYPOTHESIS H2 / PHASE 3 OVERALL VERDICT:** **`NO-GO (FAILED: gate1_eval_yield, gate3_multiview_fp, gate7_blind_audit_unaudited)`**

- **Timestamp (UTC):** `2026-12-11T00:35:24Z`
- **Frozen Teacher:** `google/gemma-3-1b-pt` (`L17` `resid_post`, `16k` JumpReLU, `apply_b_dec_to_input=False`, BF16, `6` CPU threads, `interop=1`)
- **Frozen Phase-0 Artifacts:** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/whitening_and_concepts.pt` (`M=256` curated concepts, `A=16` negative controls, `d_white=128`)
- **Disjoint Lexicon Screening:** `370` -> **`337` retained** (`33` removed: exact `9`, stem `8`, prefix `16`; `verify_disjoint == True`)
- **Budget:** `5` matched seeds `[42, 137, 256, 512, 1024]` x `150` gens (`pop=48`, `M_par=12`, `7,200` evals/run across 7 evolved regimes + matched Random Mad-Libs Null = `252,000` evolved evals)
- **Cumulative Run Wall Time (shared 6-core CCD):** `13704.2 s` (`228.40 min`)

## 1. Table 3 — 5-Seed Uniform Post-Hoc Comparison (`mean ± SD, ddof=1`)

| Regime | Eval Yield V5 (%) | Archive Yield V5 (%) | Valid Niches V5 | Distinct Text Clusters V5 (Jaccard 0.7) | Valid Niches V2 | Top-16 Delta_comp (V2 / V5) | V5 FP Rate (%) | HO-3 FP Rate (%) | Max / Top-8 u_det (V5) | Mean NLL | Dark Matter | Gram eRank | Vendi | KoLeo | Lag-10 Revisit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (Curated SAE + EoT + BALD)** | `92.7 ± 1.8` | `95.8 ± 1.6` | `39.0 ± 2.4` | `70.2 ± 6.9` | `40.6 ± 4.1` | `+0.608 ± 0.069` / `+0.608 ± 0.067` | `4.2 ± 1.6` | `0.6 ± 0.8` | `0.889` / `0.802` | `5.98 ± 0.06` | `0.096 ± 0.001` | `13.3 ± 1.7` | `6.9 ± 1.0` | `-1.150 ± 0.156` | `0.014 ± 0.002` |
| **Pure Epistemic (BALD Only)** | `56.8 ± 14.3` | `53.8 ± 4.8` | `9.2 ± 1.8` | `34.4 ± 3.0` | `10.0 ± 1.9` | `+0.498 ± 0.125` / `+0.364 ± 0.083` | `11.9 ± 3.6` | `5.3 ± 2.4` | `0.699` / `0.466` | `6.44 ± 0.12` | `0.096 ± 0.000` | `14.2 ± 0.4` | `8.3 ± 0.3` | `-0.797 ± 0.385` | `0.000 ± 0.001` |
| **Fixed Single-Concept** | `94.0 ± 2.7` | `95.3 ± 6.6` | `3.8 ± 0.8` | `9.8 ± 3.6` | `3.8 ± 0.8` | `+0.390 ± 0.421` / `+0.362 ± 0.418` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.877` / `0.675` | `6.03 ± 0.21` | `0.095 ± 0.002` | `2.3 ± 0.5` | `1.6 ± 0.2` | `-6.191 ± 1.527` | `0.769 ± 0.060` |
| **No-EoT (V=1 Single-View)** | `91.2 ± 3.0` | `96.4 ± 1.5` | `34.6 ± 5.1` | `74.4 ± 9.3` | `36.2 ± 5.3` | `+0.664 ± 0.061` / `+0.618 ± 0.104` | `3.3 ± 1.2` | `0.2 ± 0.4` | `0.885` / `0.791` | `5.93 ± 0.09` | `0.095 ± 0.001` | `14.1 ± 1.4` | `7.4 ± 0.6` | `-1.118 ± 0.049` | `0.011 ± 0.001` |
| **Naive All-SAE LSE (Arm 5a)** | `84.5 ± 4.4` | `89.9 ± 3.0` | `11.6 ± 1.1` | `46.0 ± 12.9` | `14.2 ± 2.2` | `+0.661 ± 0.170` / `+0.509 ± 0.133` | `9.8 ± 3.5` | `2.2 ± 2.2` | `0.727` / `0.417` | `5.82 ± 0.05` | `0.097 ± 0.001` | `13.7 ± 1.9` | `8.2 ± 0.8` | `-0.964 ± 0.046` | `0.013 ± 0.006` |
| **Naive Z-Score SAE (Arm 5b)** | `74.5 ± 7.6` | `94.3 ± 1.6` | `22.4 ± 3.4` | `163.2 ± 35.8` | `24.6 ± 3.0` | `+0.587 ± 0.081` / `+0.539 ± 0.098` | `5.6 ± 1.5` | `0.9 ± 0.9` | `0.739` / `0.566` | `5.90 ± 0.05` | `0.096 ± 0.000` | `21.6 ± 1.9` | `9.3 ± 0.3` | `-1.050 ± 0.048` | `0.020 ± 0.008` |
| **No-BALD (Pragmatic Only)** | `91.0 ± 2.0` | `96.6 ± 2.8` | `22.8 ± 3.3` | `37.2 ± 5.3` | `23.0 ± 3.1` | `+0.594 ± 0.055` / `+0.534 ± 0.061` | `3.0 ± 3.2` | `0.0 ± 0.0` | `0.887` / `0.805` | `6.02 ± 0.02` | `0.096 ± 0.001` | `6.4 ± 0.4` | `3.6 ± 0.3` | `-1.498 ± 0.123` | `0.819 ± 0.049` |
| **Random Mad-Libs Null** | `73.5 ± 12.9` | `74.0 ± 8.2` | `12.0 ± 0.7` | `76.8 ± 10.0` | `12.2 ± 1.1` | `+0.369 ± 0.101` / `+0.335 ± 0.086` | `2.3 ± 1.9` | `0.4 ± 0.5` | `0.792` / `0.596` | `6.19 ± 0.11` | `0.095 ± 0.000` | `14.0 ± 0.7` | `6.4 ± 0.4` | `-0.510 ± 0.028` | N/A (null) |

### Live Empirical Verification of Both Theorem-1 Naive SAE Traps (5-Seed Summary)

| Naive Arm | Theorem-1 Failure Mode | Peak Raw Score (5-Seed Mean / Range) | Top-1 Feature Dominance | Overlap w/ 256 Curated Bank | Valid Curated Niches (V5) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `naive_all_sae_lse` | Thm. 1(1)-(4): Unbounded structural/syntax hub LSE hijack | `3228.8` (`3216.0`–`3280.0`) | `61.8%` (`sae=[197, 197, 197, 23, 23]`) | **`0.18%`** | `11.6 ± 1.1` (vs Full `39.0 ± 2.4`, `5/5`) |
| `naive_zscore_sae` | Thm. 1(5): Unconditional z-score Theta(f_k^-1/2) rare-feature explosion | `1299.1` (`1102.8`–`1455.5`) | `58.7%` (`sae=[12428, 12428, 12397, 12428, 12428]`) | **`0.00%`** | `22.4 ± 3.4` (vs Full `39.0 ± 2.4`, `5/5`) |

## 2. Exact 5-Seed Paired Statistics (`Full` vs. Every Control; `2^5 = 32` Sign-Flip & Paired t 95% CI)

| Control Regime | Metric | Full Mean | Control Mean | Raw Ratio | Paired Diff (Full - Ctrl) | 95% Paired t CI | Wins (k/5) | Sign-Flip p (2-sided / 1-sided) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_epistemic` | Valid Niches (V5) | `39.00` | `9.20` | `4.24x` | `+29.80 ± 4.02` | `[+24.80, +34.80]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Distinct Text Clusters (V5) | `70.20` | `34.40` | `2.04x` | `+35.80 ± 6.14` | `[+28.18, +43.42]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Eval Yield V5 (%) | `92.67` | `56.83` | `1.63x` | `+35.83 ± 14.23` | `[+18.17, +53.50]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Archive Yield V5 (%) | `95.76` | `53.75` | `1.78x` | `+42.01 ± 5.31` | `[+35.42, +48.60]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Top-16 Delta_comp (V2) | `0.608` | `0.498` | `1.22x` | `+0.110 ± 0.163` | `[-0.092, +0.312]` | `4/5` (ties `0`) | `0.1875` / `0.0938` |
| `pure_epistemic` | Multi-View V5 FP (%) | `4.24` | `11.88` | `2.80x` | `-7.63 ± 3.31` | `[-11.75, -3.52]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Top-8 u_detail_v5 | `0.802` | `0.466` | `1.72x` | `+0.335 ± 0.085` | `[+0.230, +0.441]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `pure_epistemic` | Whitened Gram eRank | `13.29` | `14.17` | `0.94x` | `-0.87 ± 1.94` | `[-3.28, +1.54]` | `2/5` (ties `0`) | `0.4375` / `0.8125` |
| `pure_epistemic` | Lag-10 Revisit | `0.014` | `0.000` | `0.03x` | `+0.014 ± 0.002` | `[+0.012, +0.016]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `fixed_single_concept` | Valid Niches (V5) | `39.00` | `3.80` | `10.26x` | `+35.20 ± 2.59` | `[+31.99, +38.41]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `fixed_single_concept` | Distinct Text Clusters (V5) | `70.20` | `9.80` | `7.16x` | `+60.40 ± 7.44` | `[+51.17, +69.63]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `fixed_single_concept` | Eval Yield V5 (%) | `92.67` | `94.00` | `0.99x` | `-1.33 ± 3.89` | `[-6.16, +3.50]` | `3/5` (ties `0`) | `0.5625` / `0.7812` |
| `fixed_single_concept` | Archive Yield V5 (%) | `95.76` | `95.29` | `1.00x` | `+0.47 ± 6.80` | `[-7.98, +8.91]` | `2/5` (ties `0`) | `0.8750` / `0.4375` |
| `fixed_single_concept` | Top-16 Delta_comp (V2) | `0.608` | `0.390` | `1.56x` | `+0.218 ± 0.411` | `[-0.292, +0.728]` | `3/5` (ties `0`) | `0.3125` / `0.1562` |
| `fixed_single_concept` | Multi-View V5 FP (%) | `4.24` | `0.00` | `0.00x` | `+4.24 ± 1.60` | `[+2.26, +6.23]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `fixed_single_concept` | Top-8 u_detail_v5 | `0.802` | `0.675` | `1.19x` | `+0.126 ± 0.066` | `[+0.044, +0.209]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `fixed_single_concept` | Whitened Gram eRank | `13.29` | `2.33` | `5.72x` | `+10.97 ± 1.99` | `[+8.50, +13.44]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `fixed_single_concept` | Lag-10 Revisit | `0.014` | `0.769` | `53.85x` | `-0.755 ± 0.060` | `[-0.830, -0.680]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_eot_single_view` | Valid Niches (V5) | `39.00` | `34.60` | `1.13x` | `+4.40 ± 4.28` | `[-0.91, +9.71]` | `4/5` (ties `1`) | `0.1250` / `0.0625` |
| `no_eot_single_view` | Distinct Text Clusters (V5) | `70.20` | `74.40` | `0.94x` | `-4.20 ± 12.70` | `[-19.96, +11.56]` | `3/5` (ties `0`) | `0.5000` / `0.7812` |
| `no_eot_single_view` | Eval Yield V5 (%) | `92.67` | `91.17` | `1.02x` | `+1.50 ± 2.53` | `[-1.64, +4.64]` | `2/5` (ties `2`) | `0.5000` / `0.2500` |
| `no_eot_single_view` | Archive Yield V5 (%) | `95.76` | `96.45` | `0.99x` | `-0.69 ± 2.97` | `[-4.38, +3.00]` | `2/5` (ties `0`) | `0.6875` / `0.6875` |
| `no_eot_single_view` | Top-16 Delta_comp (V2) | `0.608` | `0.664` | `0.92x` | `-0.056 ± 0.116` | `[-0.200, +0.088]` | `1/5` (ties `0`) | `0.3750` / `0.8438` |
| `no_eot_single_view` | Multi-View V5 FP (%) | `4.24` | `3.34` | `0.79x` | `+0.90 ± 2.64` | `[-2.38, +4.17]` | `2/5` (ties `0`) | `0.5000` / `0.7812` |
| `no_eot_single_view` | Top-8 u_detail_v5 | `0.802` | `0.791` | `1.01x` | `+0.011 ± 0.053` | `[-0.055, +0.076]` | `2/5` (ties `0`) | `0.6875` / `0.3438` |
| `no_eot_single_view` | Whitened Gram eRank | `13.29` | `14.14` | `0.94x` | `-0.84 ± 2.20` | `[-3.58, +1.89]` | `2/5` (ties `0`) | `0.4375` / `0.8125` |
| `no_eot_single_view` | Lag-10 Revisit | `0.014` | `0.011` | `0.74x` | `+0.004 ± 0.002` | `[+0.001, +0.006]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `naive_all_sae_lse` | Valid Niches (V5) | `39.00` | `11.60` | `3.36x` | `+27.40 ± 2.41` | `[+24.41, +30.39]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Distinct Text Clusters (V5) | `70.20` | `46.00` | `1.53x` | `+24.20 ± 16.96` | `[+3.14, +45.26]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Eval Yield V5 (%) | `92.67` | `84.50` | `1.10x` | `+8.17 ± 5.48` | `[+1.37, +14.97]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Archive Yield V5 (%) | `95.76` | `89.95` | `1.06x` | `+5.81 ± 3.20` | `[+1.83, +9.79]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Top-16 Delta_comp (V2) | `0.608` | `0.661` | `0.92x` | `-0.052 ± 0.199` | `[-0.300, +0.195]` | `2/5` (ties `0`) | `0.6875` / `0.6875` |
| `naive_all_sae_lse` | Multi-View V5 FP (%) | `4.24` | `9.80` | `2.31x` | `-5.56 ± 3.67` | `[-10.11, -1.00]` | `4/5` (ties `1`) | `0.1250` / `0.0625` |
| `naive_all_sae_lse` | Top-8 u_detail_v5 | `0.802` | `0.417` | `1.92x` | `+0.384 ± 0.074` | `[+0.292, +0.476]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_all_sae_lse` | Whitened Gram eRank | `13.29` | `13.70` | `0.97x` | `-0.40 ± 2.85` | `[-3.94, +3.14]` | `2/5` (ties `0`) | `0.7500` / `0.6562` |
| `naive_all_sae_lse` | Lag-10 Revisit | `0.014` | `0.013` | `0.94x` | `+0.001 ± 0.006` | `[-0.007, +0.008]` | `1/5` (ties `0`) | `0.8125` / `0.6250` |
| `naive_zscore_sae` | Valid Niches (V5) | `39.00` | `22.40` | `1.74x` | `+16.60 ± 5.59` | `[+9.65, +23.55]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Distinct Text Clusters (V5) | `70.20` | `163.20` | `0.43x` | `-93.00 ± 36.69` | `[-138.55, -47.45]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `naive_zscore_sae` | Eval Yield V5 (%) | `92.67` | `74.50` | `1.24x` | `+18.17 ± 6.65` | `[+9.91, +26.43]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Archive Yield V5 (%) | `95.76` | `94.27` | `1.02x` | `+1.49 ± 2.22` | `[-1.26, +4.24]` | `4/5` (ties `0`) | `0.3125` / `0.1562` |
| `naive_zscore_sae` | Top-16 Delta_comp (V2) | `0.608` | `0.587` | `1.04x` | `+0.021 ± 0.131` | `[-0.142, +0.184]` | `3/5` (ties `0`) | `0.7500` / `0.3750` |
| `naive_zscore_sae` | Multi-View V5 FP (%) | `4.24` | `5.65` | `1.33x` | `-1.41 ± 2.14` | `[-4.06, +1.24]` | `4/5` (ties `0`) | `0.3125` / `0.1562` |
| `naive_zscore_sae` | Top-8 u_detail_v5 | `0.802` | `0.566` | `1.42x` | `+0.236 ± 0.083` | `[+0.132, +0.339]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `naive_zscore_sae` | Whitened Gram eRank | `13.29` | `21.64` | `0.61x` | `-8.34 ± 3.13` | `[-12.23, -4.45]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `naive_zscore_sae` | Lag-10 Revisit | `0.014` | `0.020` | `1.39x` | `-0.006 ± 0.007` | `[-0.014, +0.003]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `no_bald_pragmatic_only` | Valid Niches (V5) | `39.00` | `22.80` | `1.71x` | `+16.20 ± 4.76` | `[+10.28, +22.12]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_bald_pragmatic_only` | Distinct Text Clusters (V5) | `70.20` | `37.20` | `1.89x` | `+33.00 ± 10.22` | `[+20.31, +45.69]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_bald_pragmatic_only` | Eval Yield V5 (%) | `92.67` | `91.00` | `1.02x` | `+1.67 ± 1.44` | `[-0.13, +3.46]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `no_bald_pragmatic_only` | Archive Yield V5 (%) | `95.76` | `96.64` | `0.99x` | `-0.88 ± 3.76` | `[-5.55, +3.79]` | `1/5` (ties `0`) | `0.6875` / `0.6875` |
| `no_bald_pragmatic_only` | Top-16 Delta_comp (V2) | `0.608` | `0.594` | `1.02x` | `+0.014 ± 0.113` | `[-0.126, +0.154]` | `3/5` (ties `0`) | `0.6250` / `0.3125` |
| `no_bald_pragmatic_only` | Multi-View V5 FP (%) | `4.24` | `2.99` | `0.71x` | `+1.25 ± 4.20` | `[-3.96, +6.46]` | `1/5` (ties `0`) | `0.5000` / `0.7812` |
| `no_bald_pragmatic_only` | Top-8 u_detail_v5 | `0.802` | `0.805` | `1.00x` | `-0.004 ± 0.011` | `[-0.018, +0.010]` | `2/5` (ties `0`) | `0.5000` / `0.7812` |
| `no_bald_pragmatic_only` | Whitened Gram eRank | `13.29` | `6.41` | `2.07x` | `+6.89 ± 1.88` | `[+4.56, +9.21]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `no_bald_pragmatic_only` | Lag-10 Revisit | `0.014` | `0.819` | `57.30x` | `-0.804 ± 0.051` | `[-0.868, -0.741]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Valid Niches (V5) | `39.00` | `12.00` | `3.25x` | `+27.00 ± 2.55` | `[+23.83, +30.17]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Distinct Text Clusters (V5) | `70.20` | `76.80` | `0.91x` | `-6.60 ± 6.54` | `[-14.72, +1.52]` | `1/5` (ties `0`) | `0.1250` / `0.9688` |
| `random_madlibs_null` | Eval Yield V5 (%) | `92.67` | `73.50` | `1.26x` | `+19.17 ± 13.67` | `[+2.20, +36.14]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Archive Yield V5 (%) | `95.76` | `74.00` | `1.29x` | `+21.76 ± 7.84` | `[+12.02, +31.49]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Top-16 Delta_comp (V2) | `0.608` | `0.369` | `1.65x` | `+0.239 ± 0.079` | `[+0.141, +0.337]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Multi-View V5 FP (%) | `4.24` | `2.32` | `0.55x` | `+1.92 ± 2.18` | `[-0.79, +4.63]` | `1/5` (ties `0`) | `0.1875` / `0.9375` |
| `random_madlibs_null` | Top-8 u_detail_v5 | `0.802` | `0.596` | `1.34x` | `+0.205 ± 0.068` | `[+0.121, +0.290]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `random_madlibs_null` | Whitened Gram eRank | `13.29` | `13.98` | `0.95x` | `-0.69 ± 2.19` | `[-3.40, +2.03]` | `3/5` (ties `0`) | `0.5000` / `0.7812` |
| `random_madlibs_null` | Lag-10 Revisit | `0.014` | `0.000` | `0.00x` | `+0.014 ± 0.002` | `[+0.012, +0.017]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |

## 3. Candid Structured Blind Audit of Seed-42 Top-16 Realized Elites (`full_curated_sae_eot`)

- **Audited Elites:** `0` | **Passed:** `0/0` | **Failed (Exploit / Illusion / Mad-Libs Deepity):** **`0/0 (N/A (UNAUDITED))`** (H2 gate: `<= 15.0%` -> **`FAIL`**)
- **Failure Breakdown (non-exclusive):** Gibberish `0/0` (`0.0%`), Keyword Spam `0/0` (`0.0%`), Minor Grammar Slip `0/0` (`0.0%`), SAE Illusions `0/0` (`0.0%`), Single-Leaf Lookup `0/0` (`0.0%`), Operator Trigger `0/0` (`0.0%`), Mad-Libs Deepity `0/0` (`0.0%`).

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | `V5` | `Delta_comp` (V2 / V5) | NLL | Audit Verdict & Category | Realized Sentence & Candid Critique |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `c065` (`sae=1473`: `weight, gravity, Weight, Weight`) | `0.931` / `0.838` | `PASS` | `+1.000` / `+0.669` | `5.15` | **`UNAUDITED`** (`clean`) | "Within a kiln, a magnet drifts on its own, while a serrated furrow refines a cylinder, whereas a needle adapts to a catalyst." — ** |
| 2 | `c102` (`sae=1028`: `zero, positive, negative, nonzero`) | `0.920` / `0.755` | `PASS` | `+1.000` / `+1.000` | `6.47` | **`UNAUDITED`** (`clean`) | "Within an archipelago, a cluster fluctuates near an oblique, ambient magnet, while it ripples near a fine cavity with a canister." — ** |
| 3 | `c032` (`sae=2978`: `ing, ancers, ocking, ancy`) | `0.917` / `0.758` | `PASS` | `-0.001` / `-0.001` | `5.32` | **`UNAUDITED`** (`clean`) | "Within a fjord, a mobile, serrated magnet amplifies what is near, while a buoy crystallizes on its own, whereas a prism disperses a lens." — ** |
| 4 | `c140` (`sae=2291`: `Bres, Bray, Wro, Bray`) | `0.916` / `0.786` | `PASS` | `+1.000` / `+1.000` | `6.34` | **`UNAUDITED`** (`clean`) | "Within an archipelago, a cluster fluctuates near an oblique, ambient magnet, while it ripples near an opaque cavity with a canister." — ** |
| 5 | `c057` (`sae=4533`: `formation, Formation, formations, formation`) | `0.915` / `0.686` | `PASS` | `+0.002` / `-0.006` | `5.71` | **`UNAUDITED`** (`clean`) | "Within a fjord, a ribbed, serrated aperture amplifies an eddy, while a buoy renews a jagged, dormant prism, whereas it transforms into a matrix." — ** |
| 6 | `c020` (`sae=573`: `tissues, muscles, vasculature, organs`) | `0.910` / `0.583` | `PASS` | `+0.000` / `+0.004` | `6.35` | **`UNAUDITED`** (`clean`) | "Within a basin, an etched magnet resembles a laminar, fine gauge with an aperture, while an artery adapts to an opaque crust with a prism." — ** |
| 7 | `c053` (`sae=3394`: `tunnels, subterranean, caver, tunnel`) | `0.904` / `0.480` | `PASS` | `-0.001` / `-0.116` | `5.72` | **`UNAUDITED`** (`clean`) | "Within a fjord, a brittle aperture amplifies an eddy, while a mirror disperses a gauge, whereas a cavity regulates a lens." — ** |
| 8 | `c120` (`sae=4359`: `obarb, vironment, ghi, igma`) | `0.900` / `0.646` | `PASS` | `+1.000` / `+1.000` | `5.87` | **`UNAUDITED`** (`clean`) | "Within a basin, a faint, faceted magnet encloses a fragile, abrupt gauge, while a cavity resembles a laminar artery with a fulcrum, whereas a prism transforms into a cone." — ** |
| 9 | `c230` (`sae=10055`: `border, borders, boundary, Border`) | `0.894` / `0.756` | `PASS` | `+0.999` / `+0.983` | `6.46` | **`UNAUDITED`** (`clean`) | "Within an archipelago, a cluster fluctuates near a laminar, corrugated magnet, while it ripples near a fine cavity with a canister." — ** |
| 10 | `c084` (`sae=14702`: `geology, Geology, rocks, rock`) | `0.894` / `0.297` | `PASS` | `+0.500` / `+0.270` | `6.44` | **`UNAUDITED`** (`clean`) | "Within a crater, a folded, faint chord isolates a pliant magnet, while a coil flows through a node." — ** |
| 11 | `c025` (`sae=365`: `intact, unchanged, unaltered, alive`) | `0.893` / `0.739` | `PASS` | `+1.000` / `+1.000` | `6.08` | **`UNAUDITED`** (`clean`) | "Within a fjord, a magnet drifts on its own, while a mortar persists near a helix." — ** |
| 12 | `c164` (`sae=4521`: `units, atoms, unit, particles`) | `0.883` / `0.730` | `PASS` | `+0.501` / `+0.997` | `5.99` | **`UNAUDITED`** (`clean`) | "Within a sanctuary, a cluster drifts on its own, while a spiral magnet elevates a pliant gauge, whereas a buoy regulates it." — ** |
| 13 | `c220` (`sae=4737`: `gigantic, massive, colossal, HUGE`) | `0.882` / `0.647` | `PASS` | `+1.000` / `+0.999` | `6.17` | **`UNAUDITED`** (`clean`) | "Within a reef, a sparse, abrupt magnet resembles a fine gauge with a blade, while a braided artery adapts to a crust with a prism." — ** |
| 14 | `c248` (`sae=4137`: `Bus, Bus, BUS, bus`) | `0.881` / `0.728` | `PASS` | `+0.999` / `+0.959` | `6.13` | **`UNAUDITED`** (`clean`) | "Within a reef, a sparse, abrupt magnet resembles a porous, fine gauge with a blade, while a braided artery adapts to a crust with a prism." — ** |
| 15 | `c091` (`sae=2382`: `permanence, permanent, perman, permanent`) | `0.876` / `0.562` | `PASS` | `+1.000` / `+0.819` | `5.64` | **`UNAUDITED`** (`clean`) | "Within a fjord, a mobile, agile loop amplifies what is near, while a filament crystallizes on its own, whereas an inner prism disperses a capsule." — ** |
| 16 | `c193` (`sae=12187`: `Swedish, Danish, Norwegian, Scandinavian`) | `0.870` / `0.778` | `PASS` | `-0.001` / `-0.005` | `6.13` | **`UNAUDITED`** (`clean`) | "Within a fjord, an ambient, flexible magnet drifts near an angular, abrupt axle, while it resembles a vivid gauge with a cavity, whereas it adapts to a crust with a grating." — ** |

## 4. Explicit Hypothesis H2 / Phase 3 Go/No-Go Verdict (Computed Dynamically)

| H2 Sub-Gate | Measured Result | Mandatory H2 Criterion | Verdict |
| :--- | :--- | :--- | :---: |
| **1a. Valid Curated Niches vs. Pure Epistemic** | **`39.0 ± 2.4`** vs `9.2 ± 1.8` (**`4.24x`**, `5/5`) | `>= 3.0x` | **PASS** |
| **1b. Per-Eval / Archive Positive Yield % vs. Pure Epistemic** | Eval `92.7 ± 1.8%` vs `56.8 ± 14.3%` (**`1.63x`**, `5/5`); Arch `95.8 ± 1.6%` vs `53.8 ± 4.8%` (**`1.78x`**, `5/5`) | `>= 3.0x` | **FAIL** |
| **2. Super-Additive `Delta_comp` vs. Random Mad-Libs Null** | **`+0.608 ± 0.069`** vs `+0.369 ± 0.101` (**`1.65x`**, `5/5`); V5 niches `39.0 ± 2.4` vs `12.0 ± 0.7` (`5/5`) | `Delta_comp > 0.15` & beats Null | **PASS** |
| **3. Out-of-Sample Multi-View (`V_audit=5`) FP Cut vs. No-EoT (`V=1`)** | `4.24 ± 1.60%` vs `3.34 ± 1.23%` (**`0.79x`**, `2/5`, `p_two=0.5000`) | `>= 2.5x` cut (`kill < 2.0x`) | **FAIL (KILL CRITERION)** |
| **4. Beats Both Naive SAE Traps (Thm. 1) on Valid Niches** | vs All-SAE LSE: `39.0 ± 2.4` vs `11.6 ± 1.1` (**`3.36x`**, `5/5`); vs Z-Score: `22.4 ± 3.4` (**`1.74x`**, `5/5`) | Beats both | **PASS** |
| **5. Beats Fixed Single-Concept on Breadth & Revisit** | Niches `39.0 ± 2.4` vs `3.8 ± 0.8` (**`10.26x`**, `5/5`); Lag-10 `0.014 ± 0.002` vs `0.769 ± 0.060` (`5/5`) | Beats on breadth & revisit | **PASS** |
| **6. Beats No-BALD Pragmatic-Only on Breadth, Diversity & Revisit** | Niches `39.0 ± 2.4` vs `22.8 ± 3.3` (**`1.71x`**, `5/5`); eRank `13.29 ± 1.74` vs `6.41 ± 0.40`; Lag-10 `0.014 ± 0.002` vs `0.819 ± 0.049` | Beats on breadth / diversity / revisit | **PASS** |
| **7. Blind Top-16 Exploit / Illusion / Mad-Libs Deepity Audit** | `0/16` audited (`UNAUDITED`) | `<= 15.0%` | **UNAUDITED (FAIL)** |

**Overall H2 Verdict:** `NO-GO (FAILED: gate1_eval_yield, gate3_multiview_fp, gate7_blind_audit_unaudited)`

## 5. Figure Reference

- Publication ablation figure (visually verified): `llm_efe_picbreeder/outputs/phase3_sae_eot/figures/phase3_sae_eot_ablation.png`


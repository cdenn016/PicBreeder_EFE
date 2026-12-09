# Wave C: Paper 2 and Paper 3 Targeted Post-Audit Re-Verification Report

- **Timestamp (UTC):** `2026-12-09T16:49:12Z`
- **Seeds:** `[42, 137, 256, 512, 1024]` (`ddof=1` sample SD, exact `2^5` paired sign-flip & exact Wilcoxon signed-rank `p`).
- **Codebase:** Remediated `llm_efe_picbreeder` (`feat/p4-plasticity-frontier` @ `75e4bb3`), 6 CPU threads, `SafeTailEvaluator` / BF16 consensus guard active on all live LLM tail evaluations.

---

## Part A: Paper 2 Targeted Post-Audit Re-Verification

### A.1 `LC-02`: Track 1 `ufr_suite.py` Dense-Twin Forgetting vs. Own `init_pred`

Measuring `held_out_mse` and `after_held_only` against each twin's own `init_pred` eliminates the pre-edit distillation residual charged as forgetting at step 0 (`0.000000` exact 0-step forgetting across all 90 ports and all 3 teachers).

| Teacher | 0-Step Max MSE (Pre -> Fix) | Compat Adam Sparse vs. SGD Twin (Pre -> Fix) | Compat Adam Sparse vs. UFR+X (Pre -> Fix) | Compat Adam Sparse vs. ReLU Twin (Pre -> Fix) | Unrelated SAE Drift SGD/Sparse (Pre -> Fix) |
|---|---:|---:|---:|---:|---:|
| Gemma-3-1B (L17) | 0.005636 -> **0.00e+00** | 1.73x (5/5) -> **1.32x** (4/5, p1=0.0938) | 1.56x (5/5) -> **1.23x** (3/5, p1=0.1250) | 2.35x (5/5) -> **1.52x** (4/5, p1=0.0625) | 1.87x (5/5) -> **1.24x** (5/5, p1=0.0312) |
| Gemma-2-2B Matryoshka (L20) | 0.001215 -> **0.00e+00** | 3.22x (5/5) -> **2.05x** (4/5, p1=0.1250) | 2.57x (5/5) -> **2.52x** (5/5, p1=0.0312) | 4.68x (5/5) -> **3.12x** (4/5, p1=0.0625) | 2.73x (5/5) -> **1.84x** (4/5, p1=0.0938) |
| Z_17 x Z_17 Algo | 0.119384 -> **0.00e+00** | 15.48x (3/5) -> **9.00x** (4/5, p1=0.1250) | 0.76x (3/5) -> **1.16x** (4/5, p1=0.1562) | 20.59x (4/5) -> **10.67x** (5/5, p1=0.0312) | 2.52x (4/5) -> **1.49x** (5/5, p1=0.0312) |

### A.2 `LS-03`: Track 2B AST-DAG Non-Double-Counted Stitch MDL Compression

| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix | Post-Fix | Note |
|---|---:|---:|---|
| Compressed Node Ratio | 2.306x +/- 0.662 | **2.306x +/- 0.662** | Unchanged (`2.31x`) |
| Compressed MDL Savings (bits) | 975.8 +/- 691.3 | **1080.2 +/- 833.8** | Recursive nested macro edges recovered |
| Live MDL Savings (bits) | 940.2 +/- 710.0 | **897.7 +/- 808.1** | Subtracted `len(m.arg_slots)` boundary edges |
| Live vs. Compressed `raw_mdl_bits_total` max diff | non-zero | **0.00e+00** | Exact invariance verified on 5/5 seeds |

### A.3 `LS-06` + `LS-04`: Track 3 Shared-Weight Bridge (Unswapped XOR Metrics + `step_other_va` + Polish Rollback)

| Comparison / Metric (5 Seeds, ddof=1) | Pre-Fix (11/12 gates) | Post-Fix (10/12 gates) |
|---|---:|---:|
| Compat Adam Other-7: Dense UFR+X / Sparse | 49.51x (5/5, p1=0.0312) | **35.46x** (5/5, p1=0.0312) |
| Compat Adam Other-7: Dense SGD Twin / Sparse | 18.31x (5/5, p1=0.0312) | **17.96x** (5/5, p1=0.0312) |
| Compat Adam Other-7: Rank-4 LoRA Twin / Sparse | 7.09x (4/5, p1=0.0625) | **22.43x** (5/5, p1=0.0312) |
| 3-Step Seq Untouched-5: Rank-4 LoRA / Sparse | 4.75x (5/5, p1=0.0312) | **5.92x** (5/5, p1=0.0312) |
| Incompat 4-Skill XOR Adapt Dissociation | 8.48x (5/5, p1=0.0312) | **4.30x** (5/5, p1=0.0312) |
| Incompat XOR `other_channels_forgetting_mse` (train / unseen val) | 0.00064 / 0.00334 (swapped) | **0.00091 / 0.00078** (unswapped; `same_out=0.00043`) |
| 3-Step Seq `other_channels_val_forgetting_mse` (`step_other_va`) | 0.00556 (was `cum_untouched_va`) | **0.00103** (true `step_other_va`) |

### A.4 `LC-04` / `LC-05` / `LG-16`: Clean ISTA, Clean `NaiveZScoreSaeScorer`, and Zero-Overlap Cross-Family Transfer

- **`LC-05` (`NaiveZScoreSaeScorer` `-inf` dead mask, `D_SAE=16384`, `d_active=13708`, `d_dead=2676`):** On all-zero dead input, `u_broad` shifts from `-0.0751` to **`-0.1420`** and `max_z` from `+0.0000` to **`-0.0313`**. On 80 real Phase 3B Cascading elites, **`0/80`** changed by `> 1e-4` (`max |diff| = 6.10e-05`).
- **`LC-04` (Clean 5-Step ISTA with `top0 > eps`):** Track 2A Phase 3B Cascading `100.0% -> 100.0%`, Flat `98.8% -> 98.8%`; Phase 5B Cascading-3600 `100.0% -> 100.0%`, Flat-3600 `100.0% -> 100.0%`, Gemma-2-2B Matryoshka `100.0% -> 100.0%`, JumpReLU `95.0% -> 95.0%`; Track 2B Cascading+Stitch `98.2% -> 100.0%`, Flat/Direct/Null `100.0% -> 100.0%`.
- **`LG-16` (Zero-Overlap Null Probes + Consistent Whitening):** Removing positive-to-null probe leakage *strengthens* cross-family AUROC across every arm:

| Suite / Arm | Pythia-160M AUROC (Pre -> Fix) | GPT-2 AUROC (Pre -> Fix) |
|---|---:|---:|
| Track 2A 5B `llm_mut_cascading_3600` | 0.846 -> **0.876** (p1=9.999e-5) | 0.892 -> **0.918** (p1=9.999e-5) |
| Track 2A 5B `llm_mut_flat_3600` | 0.881 -> **0.910** (p1=9.999e-5) | 0.910 -> **0.935** (p1=9.999e-5) |
| Track 2A 5B `gemma2_2b_matryoshka_32k` | 0.817 -> **0.868** (p1=9.999e-5) | 0.802 -> **0.844** (p1=9.999e-5) |
| Track 2A 5B `gemma2_2b_jumprelu_16k` | 0.853 -> **0.883** (p1=9.999e-5) | 0.860 -> **0.903** (p1=9.999e-5) |
| Track 2B `cascading_ast_stitch` | 0.526 -> **0.648** | 0.624 -> **0.689** |
| Track 2B `flat_ast_branching` | 0.429 -> **0.584** | 0.559 -> **0.644** |
| Track 2B `direct_goal_ast` | 0.743 -> **0.747** | 0.693 -> **0.731** |
| Track 2B `random_ast_null` | 0.614 -> **0.798** | 0.637 -> **0.705** |

---

## Part B: Paper 3 Suite B2 Targeted Post-Audit Re-Verification (`LG-01` + `LG-14` + `LG-04` Disjoint Splits)

Post-audit Suite B2 runs on the remediated codebase execute **true cumulative `ContinualOLoRA`** (`LG-01`), **reconciled non-oracle `static_caa`** (`LG-14`), **clean non-degenerate SVD `loreft_r4`** (`LG-14`), unified YAML learning rates (`lr_lora=0.001`, `lr_loreft=0.002`), AND **disjoint `train`/`val`/`test`/`para` pools** (`LG-04`). Pre-fix Paper 3 Suite B2 numbers reflected verbatim split reuse (inflating raw `Cur Top-1` to `0.80-0.85`), destructive single-branch O-LoRA (`BWT ~ -0.37 to -0.39`), Gemma-2 oracle `static_caa` (`static_skill_override = 7 + i_task`), and Gemma-3 degenerate `I_d` LoReFT SVD (`4.20` intruder dims).

### B.1 Gemma-3-1B Suite B2 (5 Seeds, Mean +/- SD, ddof=1)

| Arm | Cur Top-1 (Pre -> Fix) | Final Top-1 (Pre -> Fix) | BWT Top-1 (Pre -> Fix) | Forget KL (Pre -> Fix) | T6 Wiki KL (Pre -> Fix) | Max PPL Ratio (Pre -> Fix) | Integrity-32 (Pre -> Fix) | Intruder Cnt (Pre -> Fix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `continual_olora_qv` | 0.808 -> **0.396** +/- 0.010 | 0.397 -> **0.302** +/- 0.013 | -0.372 -> **-0.068** +/- 0.022 | 1.948 -> **1.732** +/- 0.400 | 0.0764 -> **0.2174** +/- 0.0136 | 1.183x -> **1.750x** | 0.487 -> **0.575** | 0.11 -> **2.15** |
| `static_caa` | 0.255 -> **0.232** +/- 0.000 | 0.235 -> **0.214** +/- 0.000 | -0.007 -> **-0.008** +/- 0.000 | 0.040 -> **0.032** +/- 0.000 | 0.0163 -> **0.0162** +/- 0.0000 | 1.059x -> **1.050x** | 0.594 -> **0.594** | 0.00 -> **0.00** |
| `loreft_r4` | 0.530 -> **0.380** +/- 0.009 | 0.321 -> **0.176** +/- 0.014 | -0.179 -> **-0.199** +/- 0.020 | 1.039 -> **6.145** +/- 0.474 | 0.2274 -> **0.2543** +/- 0.0360 | 1.220x -> **1.465x** | 0.544 -> **0.550** | 4.20 -> **0.00** |

### B.2 Gemma-2-2B Suite B2 (5 Seeds, Mean +/- SD, ddof=1)

| Arm | Cur Top-1 (Pre -> Fix) | Final Top-1 (Pre -> Fix) | BWT Top-1 (Pre -> Fix) | Forget KL (Pre -> Fix) | T6 Wiki KL (Pre -> Fix) | Max PPL Ratio (Pre -> Fix) | Integrity-32 (Pre -> Fix) | Intruder Frac (Pre -> Fix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `continual_olora_qv` | 0.845 -> **0.401** +/- 0.012 | 0.420 -> **0.309** +/- 0.020 | -0.388 -> **-0.075** +/- 0.017 | 2.615 -> **1.500** +/- 0.227 | 0.0833 -> **0.1779** +/- 0.0094 | 1.247x -> **0.968x** | 0.731 -> **0.787** | 0.087 -> **0.603** |
| `static_caa` | 0.254 -> **0.240** +/- 0.001 | 0.244 -> **0.222** +/- 0.000 | +0.000 -> **-0.011** +/- 0.001 | 0.000 -> **0.015** +/- 0.000 | 0.0082 -> **0.0080** +/- 0.0000 | 1.056x -> **1.058x** | 0.688 -> **0.688** | 0.000 -> **0.000** |
| `loreft_r4` | 0.786 -> **0.396** +/- 0.008 | 0.520 -> **0.241** +/- 0.017 | -0.213 -> **-0.149** +/- 0.021 | 2.047 -> **3.495** +/- 0.363 | 0.1804 -> **0.1571** +/- 0.0066 | 1.006x -> **1.010x** | 0.713 -> **0.762** | 0.000 -> **0.000** |

### B.3 Verbatim vs. Disjoint Split Cross-Reference (Paper 4 Suite C1, 5 Seeds, Post-`LG-04` + Post-`LG-01`)

For full apples-to-apples transparency across all Paper 3 anchor arms on the clean disjoint `LG-04` splits (`outputs/p4_gemma3_1b/summary.json`, `outputs/p4_gemma2_2b/summary.json`):

| Model / Suite C1 Arm | Cur Top-1 | Final Top-1 (T1..T6) | BWT Top-1 | Forget KL | T6 Wiki KL | Max PPL Ratio | Integrity-32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-3-1B `p3_ufr_adam` | 0.224 +/- 0.001 | 0.225 +/- 0.001 | +0.001 +/- 0.001 | 0.001 | 0.0002 | 1.0024x | 0.594 |
| Gemma-3-1B `p3_loreft_r4` | 0.384 +/- 0.015 | 0.223 +/- 0.034 | -0.166 +/- 0.031 | 3.705 | 0.2280 | 1.2947x | 0.619 |
| Gemma-3-1B `p3_continual_olora_qv` | 0.389 +/- 0.009 | 0.343 +/- 0.008 | -0.046 +/- 0.009 | 0.778 | 0.1809 | 1.3032x | 0.512 |
| Gemma-3-1B `p3_continual_lora_qv` | 0.383 +/- 0.004 | 0.251 +/- 0.023 | -0.135 +/- 0.021 | 2.259 | 0.1838 | 1.3482x | 0.506 |
| Gemma-3-1B `dyn_sae_m256_decay` | 0.359 +/- 0.008 | 0.361 +/- 0.007 | +0.001 +/- 0.002 | 0.124 | 0.0039 | 1.0010x | 0.594 |
| Gemma-2-2B `p3_ufr_adam` | 0.238 +/- 0.001 | 0.238 +/- 0.000 | +0.000 +/- 0.001 | 0.000 | 0.0000 | 1.0013x | 0.688 |
| Gemma-2-2B `p3_loreft_r4` | 0.410 +/- 0.009 | 0.203 +/- 0.038 | -0.208 +/- 0.047 | 4.018 | 0.1631 | 1.0458x | 0.744 |
| Gemma-2-2B `p3_continual_olora_qv` | 0.405 +/- 0.006 | 0.297 +/- 0.019 | -0.111 +/- 0.020 | 1.492 | 0.2329 | 1.1186x | 0.781 |
| Gemma-2-2B `p3_continual_lora_qv` | 0.401 +/- 0.007 | 0.169 +/- 0.015 | -0.238 +/- 0.010 | 3.639 | 0.2629 | 1.2164x | 0.744 |
| Gemma-2-2B `dyn_sae_m256_decay` | 0.414 +/- 0.005 | 0.414 +/- 0.004 | +0.000 +/- 0.001 | 0.047 | 0.0164 | 1.0024x | 0.719 |

### B.4 BF16 Sanity Guard & Automated Hygiene Audit

- **Gemma-3-1B `SafeTailEvaluator`:** calls=`840`, triggered=`8`, fp32_fallbacks=`8`.
- **Gemma-2-2B `SanityGuardStats`:** calls=`1252`, retries=`171`, fp32_fallbacks=`12`.
- **Hygiene Audit (`summary.json`, `summary.csv`, `WAVE_C_P2_P3_REPORT.md`):** PASS=`True`, counts=`{'em_dash': 0, 'operatorname': 0, 'privacy': 0, 'nan_str': 0}`.

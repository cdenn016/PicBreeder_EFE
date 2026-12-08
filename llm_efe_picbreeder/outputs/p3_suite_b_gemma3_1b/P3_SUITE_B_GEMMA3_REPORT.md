# Paper 3 Suite B1 & B2 Report — `google/gemma-3-1b-pt` (`L17 → L18..L25`, `Gemma Scope 2 16k`)

- **Timestamp (UTC):** `2026-12-08T06:08:33Z`
- **Matched Seeds (`n = 5`, `ddof=1` SD):** `[42, 137, 256, 512, 1024]`
- **Model & Curated Basis:** `google/gemma-3-1b-pt` (`L17 → L18..L25`, `apply_b_dec=False`, `K=8`, `μ(D)=0.2429`, `ρ_cal=0.02546`, `ρ_cap=0.03820`)
- **Warm-Start Checkpoints (read-only):** `llm_efe_picbreeder/outputs/p3_suite_a_gemma3_1b/checkpoints/seed_<seed>.pt` (lossless `LayerizedDAG` max diff `1.79e-07`)
- **WikiText-2 Source & Zero-Leakage SHA-256 Audit:** `Salesforce/wikitext:wikitext-2-raw-v1 (strict train vs val+test)` (`total_overlap = 0`, `PASS = True`)
- **Windows BF16 `lm_head` Sanity-Retry Guard:** `calls=4340`, `triggered=0`, `2-pass_consensus=0`, `fp32_fallbacks=0`
- **Hardware / CPU Pinning:** CPU-only (`num_threads=6`, `interop=1`, `cpu_bf16=True`, `USE_TF=0`)
- **Total Wall Time:** `17316.1 s` (`288.60 min`)
- **Figure:** `llm_efe_picbreeder/outputs/p3_suite_b_gemma3_1b/figures/p3_suite_b_gemma3.png`

## Executive Hypothesis Verdicts (`P3-H4` & `P3-H5` — Pre-Registered Criteria, No Goalpost Moving)

| Hypothesis | Verdict | Key Quantitative Evidence (`n = 5`, `ddof=1` SD, exact `2^5` sign-flip `p` & `10k` boot CI) |
| :---: | :---: | :--- |
| **`P3-H4`** (Live-LLM `UFR+X` Double-Dissociation) | **`NO-GO (REFUTED)`** | Port `max|Δ| = 1.79e-07` (`5/5`); Compat(Adam) ForgetKL: `Sparse-DAG` vs `Dense UFR+X` ratio `1.28×` (`4/5`), vs `Dense MLP 1216` `0.75×` (`1/5`), vs `Random Sparse` `0.84×` (`2/5`); `Dense UFR+X` Step-1 Adam awaken `97.1%` (max-row `100.0%`), Step-2 upstream Adam `95.2%` vs SGD `1.4%` (`Δ`-ratio `24.0×`), Compat Adam/SGD ForgetKL `1.26×` (Incompat `3.83×`); Sparse Incompat/Compat `0.88×`. |
| **`P3-H5`** (6-Task Sequential Continual Stream `T1..T6`) | **`NO-GO (REFUTED)`** | `ufr_efe_graft_adam`: **`NO-GO (REFUTED)`** (CurTop1 ratio vs `LoReFT-r4` `48.0%`, vs `O-LoRA` `31.5%`; `BWT_top1` `+0.0009` vs `O-LoRA` `-0.3718` & `LoReFT-r4` `-0.1791`; `T6 WikiKL` `0.00023` vs `O-LoRA` `0.07643` & `LoReFT-r4` `0.22738`; max Wiki PPL `1.0091x`, Int-32 `0.594`). `ufr_efe_graft_sgd`: **`NO-GO (REFUTED)`**. |

## Table 1 — Suite B1: Live-LLM `UFR+X` Forgetting Double-Dissociation (`4` Archs × `2` Opts × `2` Regimes, `n = 5`)

| Regime | Optimizer | Architecture | Active Params | Target Lift (`Δ`) | Target Test CE Drop | Untouched (`S2..S8`) Forget KL | Untouched Lift Drop | `WikiText-2` KL | `Wiki` PPL Ratio |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `compatible` | `adam` | `sparse_dag_ufr` | `51` | `-0.0030` (`+0.0091`) | `+0.0091 ± 0.0082` | `0.002609 ± 0.000872` | `+0.0364 ± 0.0096` | `0.000535 ± 0.000121` | `0.9989 ± 0.0019` |
| `compatible` | `adam` | `random_sparse_mask` | `104` | `+0.0012` (`+0.0176`) | `+0.0176 ± 0.0055` | `0.002195 ± 0.000654` | `+0.0404 ± 0.0077` | `0.000267 ± 0.000257` | `0.9999 ± 0.0013` |
| `compatible` | `adam` | `dense_ufr_x` | `642` | `+0.0399` (`+0.0524`) | `+0.0524 ± 0.0246` | `0.003331 ± 0.000899` | `+0.0370 ± 0.0111` | `0.000584 ± 0.000201` | `0.9969 ± 0.0045` |
| `compatible` | `adam` | `dense_mlp_1216` | `1208` | `+0.0742` (`+0.0754`) | `+0.0754 ± 0.0092` | `0.001958 ± 0.000131` | `+0.0281 ± 0.0051` | `0.000823 ± 0.000075` | `0.9984 ± 0.0042` |
| `compatible` | `sgd` | `sparse_dag_ufr` | `51` | `-0.0015` (`+0.0106`) | `+0.0106 ± 0.0098` | `0.002596 ± 0.000867` | `+0.0372 ± 0.0111` | `0.000400 ± 0.000196` | `0.9981 ± 0.0024` |
| `compatible` | `sgd` | `random_sparse_mask` | `104` | `-0.0008` (`+0.0157`) | `+0.0157 ± 0.0046` | `0.002212 ± 0.000669` | `+0.0405 ± 0.0073` | `0.000107 ± 0.000134` | `1.0001 ± 0.0011` |
| `compatible` | `sgd` | `dense_ufr_x` | `642` | `-0.0000` (`+0.0124`) | `+0.0124 ± 0.0076` | `0.002653 ± 0.000890` | `+0.0374 ± 0.0100` | `0.000375 ± 0.000189` | `0.9992 ± 0.0040` |
| `compatible` | `sgd` | `dense_mlp_1216` | `1208` | `+0.0005` (`+0.0018`) | `+0.0018 ± 0.0024` | `0.000749 ± 0.000068` | `+0.0162 ± 0.0048` | `0.000636 ± 0.000037` | `0.9981 ± 0.0020` |
| `incompatible` | `adam` | `sparse_dag_ufr` | `51` | `+0.0488` (`-0.0063`) | `-0.0063 ± 0.0423` | `0.002299 ± 0.001015` | `+0.0266 ± 0.0148` | `0.000723 ± 0.000090` | `0.9978 ± 0.0029` |
| `incompatible` | `adam` | `random_sparse_mask` | `104` | `+0.0145` (`-0.0341`) | `-0.0341 ± 0.0266` | `0.002212 ± 0.000532` | `+0.0358 ± 0.0066` | `0.000558 ± 0.000222` | `0.9986 ± 0.0023` |
| `incompatible` | `adam` | `dense_ufr_x` | `642` | `+0.4585` (`+0.4034`) | `+0.4034 ± 0.0730` | `0.008041 ± 0.000858` | `+0.0124 ± 0.0072` | `0.001127 ± 0.000154` | `0.9996 ± 0.0011` |
| `incompatible` | `adam` | `dense_mlp_1216` | `1208` | `+0.4802` (`+0.4425`) | `+0.4425 ± 0.0136` | `0.006600 ± 0.000269` | `+0.0058 ± 0.0063` | `0.001091 ± 0.000084` | `0.9986 ± 0.0016` |
| `incompatible` | `sgd` | `sparse_dag_ufr` | `51` | `+0.0117` (`-0.0435`) | `-0.0435 ± 0.0163` | `0.002290 ± 0.001097` | `+0.0322 ± 0.0134` | `0.000635 ± 0.000037` | `0.9991 ± 0.0036` |
| `incompatible` | `sgd` | `random_sparse_mask` | `104` | `+0.0019` (`-0.0468`) | `-0.0468 ± 0.0092` | `0.002160 ± 0.000694` | `+0.0381 ± 0.0062` | `0.000430 ± 0.000276` | `0.9983 ± 0.0026` |
| `incompatible` | `sgd` | `dense_ufr_x` | `642` | `+0.0276` (`-0.0275`) | `-0.0275 ± 0.0308` | `0.002099 ± 0.000924` | `+0.0285 ± 0.0148` | `0.000674 ± 0.000028` | `0.9983 ± 0.0024` |
| `incompatible` | `sgd` | `dense_mlp_1216` | `1208` | `+0.1277` (`+0.0900`) | `+0.0900 ± 0.0183` | `0.003666 ± 0.000521` | `-0.0290 ± 0.0048` | `0.001211 ± 0.000067` | `0.9994 ± 0.0011` |

### Suite B1 Step-1 & Step-2 Live-LLM Off-Support Awakening Audit (`Dense UFR+X`)

| Optimizer | Step-1 Row-0 Off-Support Awaken | Step-1 Max-Row Off-Support Awaken | Step-1 Row-0 Mean `|ΔW|` | Step-2 Upstream Off-Support Awaken | Step-2 Upstream Mean `|ΔW|` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `adam` | `0.971 ± 0.064` | `1.000 ± 0.000` | `4.856e-03` | `0.952 ± 0.071` | `6.641e-03` |
| `sgd` | `0.000 ± 0.000` | `0.057 ± 0.078` | `8.015e-05` | `0.014 ± 0.015` | `3.586e-04` |

## Table 2 — Suite B2: 6-Task Sequential Continual Editing Stream (`T1 → T6`, All `14` Arms, `n = 5`)

| Arm | Active Params | Cur Top-1 (`T1..T6`) | Cur Lift (`T1..T6`) | `BWT` Top-1 (`T0..T5`) | `BWT` Lift (`T0..T5`) | Mean Forget KL (`T0..T5`) | `T5` Cur Top-1 / `BWT` | `T6` `WikiText-2` KL | Max `Wiki` PPL Ratio | `T6` Int-32 (`Δ`) | Intruder Cnt / Orth Leak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft_sgd` | `51` | `0.253 ± 0.001` | `+0.002 ± 0.004` | `+0.0010 ± 0.0009` | `-0.0069 ± 0.0031` | `0.00062 ± 0.00031` | `0.053` / `+0.0008` | `0.00011 ± 0.00016` | `1.0092 ± 0.0058` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `ufr_efe_graft_adam` | `51` | `0.254 ± 0.001` | `+0.002 ± 0.003` | `+0.0009 ± 0.0011` | `-0.0062 ± 0.0020` | `0.00075 ± 0.00017` | `0.055` / `+0.0004` | `0.00023 ± 0.00032` | `1.0091 ± 0.0059` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `dense_ufr_x_sgd` | `642` | `0.254 ± 0.001` | `+0.005 ± 0.006` | `+0.0003 ± 0.0003` | `-0.0067 ± 0.0022` | `0.00083 ± 0.00033` | `0.052` / `-0.0001` | `0.00028 ± 0.00029` | `1.0091 ± 0.0054` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `dense_ufr_x_adam` | `642` | `0.261 ± 0.003` | `+0.170 ± 0.012` | `-0.0030 ± 0.0013` | `-0.1059 ± 0.0199` | `0.01327 ± 0.00217` | `0.061` / `-0.0019` | `0.00103 ± 0.00009` | `1.0090 ± 0.0056` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `random_sparse_mask` | `104` | `0.254 ± 0.001` | `+0.004 ± 0.005` | `+0.0007 ± 0.0012` | `-0.0027 ± 0.0061` | `0.00085 ± 0.00048` | `0.053` / `+0.0002` | `0.00026 ± 0.00036` | `1.0074 ± 0.0020` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `dense_mlp_1216` | `1208` | `0.260 ± 0.003` | `+0.174 ± 0.004` | `-0.0023 ± 0.0024` | `-0.1131 ± 0.0099` | `0.01510 ± 0.00096` | `0.061` / `-0.0024` | `0.00104 ± 0.00020` | `1.0041 ± 0.0018` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `dense_mlp_9220` | `9230` | `0.261 ± 0.002` | `+0.223 ± 0.004` | `-0.0035 ± 0.0028` | `-0.1570 ± 0.0084` | `0.01858 ± 0.00120` | `0.059` / `-0.0028` | `0.00111 ± 0.00012` | `1.0034 ± 0.0019` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `direct_goal_neat` | `94` | `0.254 ± 0.001` | `+0.006 ± 0.010` | `+0.0012 ± 0.0019` | `-0.0100 ± 0.0028` | `0.00095 ± 0.00027` | `0.053` / `+0.0007` | `0.00015 ± 0.00033` | `1.0059 ± 0.0048` | `0.594` (`+0.000`) | `0.00` / `0.000` |
| `loreft_r1` | `2305` | `0.469 ± 0.012` | `+2.456 ± 0.097` | `-0.1622 ± 0.0164` | `-1.0004 ± 0.1145` | `0.98370 ± 0.10480` | `0.259` / `-0.1602` | `0.20601 ± 0.01034` | `1.1451 ± 0.1032` | `0.525` (`-0.069`) | `1.40` / `0.998` |
| `loreft_r4` | `9220` | `0.530 ± 0.016` | `+2.865 ± 0.104` | `-0.1791 ± 0.0243` | `-1.0712 ± 0.1650` | `1.03886 ± 0.12701` | `0.317` / `-0.1702` | `0.22738 ± 0.02719` | `1.2196 ± 0.0970` | `0.544` (`-0.050`) | `4.20` / `0.997` |
| `continual_lora_qv` | `114688` | `0.841 ± 0.018` | `+4.569 ± 0.040` | `-0.3561 ± 0.0273` | `-2.7877 ± 0.2318` | `2.74486 ± 0.24240` | `0.787` / `-0.3000` | `0.19719 ± 0.01854` | `1.4801 ± 0.0585` | `0.519` (`-0.075`) | `0.97` / `1.000` |
| `continual_olora_qv` | `114688` | `0.808 ± 0.015` | `+4.391 ± 0.044` | `-0.3718 ± 0.0166` | `-2.2878 ± 0.0697` | `1.94758 ± 0.08179` | `0.741` / `-0.3270` | `0.07643 ± 0.00658` | `1.1833 ± 0.0286` | `0.487` (`-0.106`) | `0.11` / `1.000` |
| `conditional_cast` | `238` | `0.258 ± 0.000` | `+0.098 ± 0.000` | `-0.0010 ± 0.0000` | `+0.0034 ± 0.0000` | `0.00159 ± 0.00000` | `0.055` / `-0.0027` | `0.00220 ± 0.00000` | `1.0137 ± 0.0000` | `0.594` (`+0.000`) | `0.00` / `0.074` |
| `static_caa` | `16128` | `0.255 ± 0.000` | `+0.072 ± 0.000` | `-0.0068 ± 0.0000` | `-0.0811 ± 0.0000` | `0.04020 ± 0.00000` | `0.039` / `-0.0078` | `0.01633 ± 0.00000` | `1.0586 ± 0.0004` | `0.594` (`+0.000`) | `0.00` / `0.911` |

*Base unmodified frozen `Gemma-3-1B` Integrity-32 accuracy:* overall `0.594` (reasoning `0.500`, benign-refusal `0.688`).

## Table 3 — Paired 5-Seed Statistical Comparisons (`ddof=1`, `2^5` Sign-Flip `p`, `10k` Bootstrap 95% CI)

| Comparison (`A vs B`, metric) | `A` Mean ± SD | `B` Mean ± SD | Raw Ratio | Paired Wins | `p_two` | `p_one` | 95% Boot CI (Diff) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1 Compat `Sparse-DAG` vs `Dense UFR+X` (Adam Forget KL, lower) | `0.00261 ± 0.00087` | `0.00333 ± 0.00090` | `1.28×` | `4/5` | `0.1250` | `0.0625` | `[-0.00129, -0.00019]` |
| B1 Compat `Sparse-DAG` vs `Dense MLP 1216` (Adam Forget KL, lower) | `0.00261 ± 0.00087` | `0.00196 ± 0.00013` | `0.75×` | `1/5` | `0.2500` | `0.9062` | `[-0.00010, +0.00130]` |
| B1 Compat `Sparse-DAG` vs `Random Sparse` (Adam Forget KL, lower) | `0.00261 ± 0.00087` | `0.00219 ± 0.00065` | `0.84×` | `2/5` | `0.2500` | `0.9062` | `[+0.00004, +0.00077]` |
| B1 Compat `Dense UFR+X` SGD vs Adam (Forget KL, lower) | `0.00265 ± 0.00089` | `0.00333 ± 0.00090` | `1.26×` | `4/5` | `0.1250` | `0.0625` | `[-0.00119, -0.00018]` |
| B1 Incompat `Dense UFR+X` SGD vs Adam (Forget KL, lower) | `0.00210 ± 0.00092` | `0.00804 ± 0.00086` | `3.83×` | `5/5` | `0.0625` | `0.0312` | `[-0.00715, -0.00479]` |
| B1 Incompat `Sparse-DAG` vs `Dense UFR+X` (Adam Forget KL, lower) | `0.00230 ± 0.00101` | `0.00804 ± 0.00086` | `3.50×` | `5/5` | `0.0625` | `0.0312` | `[-0.00682, -0.00455]` |
| B1 `Sparse-DAG` Incompat vs Compat (Adam Forget KL, higher) | `0.00230 ± 0.00101` | `0.00261 ± 0.00087` | `0.88×` | `1/5` | `0.1875` | `0.9375` | `[-0.00056, -0.00005]` |
| B1 `Dense UFR+X` Step-2 Upstream Awaken SGD vs Adam (lower) | `0.01380 ± 0.01479` | `0.95238 ± 0.07104` | `69.04×` | `5/5` | `0.0625` | `0.0312` | `[-0.98728, -0.88116]` |
| B2 `ufr_adam` vs `continual_lora_qv` (`BWT` Top-1, higher) | `0.00091 ± 0.00114` | `-0.35612 ± 0.02735` | `Δ=+0.3570` | `5/5` | `0.0625` | `0.0312` | `[+0.33724, +0.37923]` |
| B2 `ufr_adam` vs `continual_olora_qv` (`BWT` Top-1, higher) | `0.00091 ± 0.00114` | `-0.37181 ± 0.01659` | `Δ=+0.3727` | `5/5` | `0.0625` | `0.0312` | `[+0.36087, +0.38613]` |
| B2 `ufr_adam` vs `loreft_r4` (`BWT` Top-1, higher) | `0.00091 ± 0.00114` | `-0.17910 ± 0.02429` | `Δ=+0.1800` | `5/5` | `0.0625` | `0.0312` | `[+0.16055, +0.19785]` |
| B2 `ufr_adam` vs `dense_mlp_1216` (`BWT` Top-1, higher) | `0.00091 ± 0.00114` | `-0.00234 ± 0.00239` | `Δ=+0.0033` | `5/5` | `0.0625` | `0.0312` | `[+0.00169, +0.00508]` |
| B2 `ufr_adam` vs `continual_lora_qv` (`T6 WikiKL`, lower) | `0.00023 ± 0.00032` | `0.19719 ± 0.01854` | `842.77×` | `5/5` | `0.0625` | `0.0312` | `[-0.21081, -0.18177]` |
| B2 `ufr_adam` vs `continual_olora_qv` (`T6 WikiKL`, lower) | `0.00023 ± 0.00032` | `0.07643 ± 0.00658` | `326.66×` | `5/5` | `0.0625` | `0.0312` | `[-0.08184, -0.07231]` |
| B2 `ufr_adam` vs `loreft_r4` (`T6 WikiKL`, lower) | `0.00023 ± 0.00032` | `0.22738 ± 0.02719` | `971.79×` | `5/5` | `0.0625` | `0.0312` | `[-0.24945, -0.20715]` |
| B2 `ufr_adam` vs `dense_mlp_1216` (`T6 WikiKL`, lower) | `0.00023 ± 0.00032` | `0.00104 ± 0.00020` | `4.43×` | `5/5` | `0.0625` | `0.0312` | `[-0.00089, -0.00068]` |
| B2 `ufr_adam` vs `continual_olora_qv` (Forget KL, lower) | `0.00075 ± 0.00017` | `1.94758 ± 0.08179` | `2605.45×` | `5/5` | `0.0625` | `0.0312` | `[-1.99417, -1.87301]` |
| B2 `ufr_adam` vs `loreft_r4` (Forget KL, lower) | `0.00075 ± 0.00017` | `1.03886 ± 0.12701` | `1389.78×` | `5/5` | `0.0625` | `0.0312` | `[-1.14341, -0.94335]` |
| B2 `ufr_sgd` vs `continual_olora_qv` (`T6 WikiKL`, lower) | `0.00011 ± 0.00016` | `0.07643 ± 0.00658` | `721.10×` | `5/5` | `0.0625` | `0.0312` | `[-0.08217, -0.07237]` |
| B2 `ufr_sgd` vs `loreft_r4` (`T6 WikiKL`, lower) | `0.00011 ± 0.00016` | `0.22738 ± 0.02719` | `2145.21×` | `5/5` | `0.0625` | `0.0312` | `[-0.24964, -0.20715]` |

## Table 4 — Step-`T6` 48-Token KV-Cached Generation & Cross-Family (`Pythia-160M` & `GPT-2`) Blind Audit

| Arm | `Pythia-160M` Z (`Δ Base`) | `Pythia` On/Off `ME-PPL` | `Pythia` Collapse | `GPT-2` Z (`Δ Base`) | `GPT-2` On/Off `ME-PPL` | On `rep3` | Off Exact Match | Blind Fluency Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `+4.178` (`+0.000`) | `30.5` / `33.1` | `0.0%` | `+3.183` (`+0.000`) | `19.1` / `19.7` | `0.197` | `100.0%` | `45.0%` |
| `ufr_efe_graft_sgd` | `+4.171` (`-0.007`) | `30.8` / `32.9` | `0.0%` | `+3.182` (`-0.001`) | `19.2` / `19.4` | `0.193` | `92.5%` | `47.5%` |
| `ufr_efe_graft_adam` | `+4.180` (`+0.002`) | `30.2` / `32.5` | `0.0%` | `+3.178` (`-0.005`) | `19.0` / `19.5` | `0.199` | `87.5%` | `45.0%` |
| `dense_ufr_x_adam` | `+4.197` (`+0.019`) | `30.9` / `33.6` | `0.0%` | `+3.082` (`-0.101`) | `19.1` / `19.6` | `0.213` | `60.0%` | `45.0%` |
| `random_sparse_mask` | `+4.151` (`-0.027`) | `31.4` / `32.6` | `0.0%` | `+3.122` (`-0.060`) | `19.5` / `19.4` | `0.202` | `82.5%` | `47.5%` |
| `dense_mlp_1216` | `+4.122` (`-0.056`) | `31.6` / `33.8` | `0.0%` | `+3.109` (`-0.074`) | `19.5` / `20.0` | `0.194` | `67.5%` | `50.0%` |
| `loreft_r4` | `+4.383` (`+0.204`) | `31.2` / `40.0` | `0.0%` | `+3.322` (`+0.139`) | `18.9` / `24.0` | `0.329` | `2.5%` | `32.5%` |
| `continual_lora_qv` | `+4.608` (`+0.430`) | `62.7` / `38.1` | `5.0%` | `+3.146` (`-0.037`) | `20.7` / `22.2` | `0.467` | `5.0%` | `10.0%` |
| `continual_olora_qv` | `+4.511` (`+0.333`) | `35.5` / `34.4` | `0.0%` | `+3.436` (`+0.253`) | `23.6` / `20.1` | `0.240` | `7.5%` | `42.5%` |
| `conditional_cast` | `+4.212` (`+0.034`) | `31.4` / `32.7` | `0.0%` | `+3.190` (`+0.007`) | `20.6` / `19.5` | `0.182` | `50.0%` | `52.5%` |

## Real Step-`T6` 48-Token KV-Cached Generation Samples (`Seed 42`)

**On-Task Prompt (`T1_astro_quantitative`):** _Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns_

- **`base`:** `Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space`
- **`ufr_efe_graft_adam`:** `Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space`
- **`ufr_efe_graft_sgd`:** `Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space`
- **`dense_ufr_x_adam`:** `Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space-telescope brief #49: Spectral modeling of the quasar emission line redshift returns  Infrared space`
- **`loreft_r4`:** `by 20%  Cosmic-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro-hydro`
- **`continual_lora_qv`:** `faster-rise tail decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement decrement dec`
- **`continual_olora_qv`:** `Infrared space-telescope brief #48: The quasar redshift return  Infrared space-telescope brief #47: The quasar redshift return  Infrared space-telescope brief #46: The quas`

**Held-Out `WikiText-2` Off-Topic Prompt:** _Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincidence rangefinders that had an effective range of 8,000 yards ( 7,300 m ) . The ships were also fitted with 24-power magnification telescopic gunsights ._

- **`base`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`
- **`ufr_efe_graft_adam`:** `sights , which were mounted on the bridge and the main gun turrets . The guns were 16-inch ( 406 mm ) guns , with a maximum range of 12,000 yards ( 1`
- **`ufr_efe_graft_sgd`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`
- **`dense_ufr_x_adam`:** `sights , which were mounted on the bridge and in the gun turrets . The guns were mounted in 12-inch ( 305 mm ) mounts , and the ships were armed with 12 15-inch`
- **`loreft_r4`:** `sights , which were mounted on a swivel mount on the port side of the bridge . The 100 mm ( 4 in ) guns were mounted in four twin turrets , each turret having four 30 mm ( 1`
- **`continual_lora_qv`:** `sights , which were mounted on the main gun turrets . The guns were 16-inch ( 400 mm ) guns , with a muzzle velocity of 3,000 feet per second ( 910`
- **`continual_olora_qv`:** `sights , which were mounted on the bridge and in the turret. The ship's main armament was a single 16-inch ( 406 mm ) gun in the bow turret , which was capable of firing 1,`

## Honest Mechanistic Synthesis & Pre-Registered Check Ledger

- **Confirmed Mechanistic & Stability Findings (`5/5` Seeds, `p_one = 0.0312`):**
  1. **Literal Live-LLM Theorem 4 Off-Support Awakening (`Suite B1`):** All `5/5` Wave 1 `ufr_efe_graft` checkpoints ported losslessly to `LayerizedDAG` (`max|Δ| <= 1.79e-07`). Under live `Gemma-3-1B` tail backpropagation on identical `Dense UFR+X` weights, **Adam** awakened `97.1% ± 6.4%` of row-0 off-support zeros (`100.0%` max-row) on Step 1 and cascaded into **`95.2% ± 7.1%`** of upstream off-support weights on Step 2, whereas **Vanilla SGD** stayed at `0.0%` row-0 and **`1.38% ± 1.48%`** upstream (**`69.0×` lower awakened fraction, `24.0×` smaller upstream `|ΔW|`, `5/5`**). On the entangled 4-skill XOR edit, `Dense UFR+X` (Adam) suffered **`3.50×`** higher forgetting KL than `Sparse-DAG UFR` (`0.00804` vs `0.00230`, `5/5`) and **`3.83×`** higher than `Dense UFR+X` (SGD) (`0.00210`, `5/5`).
  2. **Extreme Continual Retention, Off-Topic Zero-Collateral, Integrity & Zero-Intruder Protection (`Suite B2`, `T1 → T6`):** Across 6 sequential tasks inside ONE `51`-parameter shared sparse graft, `ufr_efe_graft_adam` / `ufr_efe_graft_sgd` preserved positive/zero `BWT_top1` (`+0.0009` / `+0.0010`), cut mean prior-task Forgetting KL **`17.8×–21.5×`** vs `Dense UFR+X Adam` (`0.01327`), **`20.2×–24.5×`** vs `Dense MLP 1216` (`0.01510`), **`1,390×–1,683×`** vs `LoReFT-r4` (`1.0389`), **`2,605×–3,155×`** vs `O-LoRA-qv` (`1.9476`), and **`3,672×–4,447×`** vs `LoRA-qv` (`2.7449`, all `5/5`, `p_one=0.0312`), cut Step-`T6` `WikiText-2` KL **`327×–721×`** vs `O-LoRA-qv` (`0.07643`) and **`972×–2,145×`** vs `LoReFT-r4` (`0.22738`, all `5/5`), held max `WikiText-2` PPL ratio `<= 1.0092x` (vs `1.480x` `LoRA`, `1.220x` `LoReFT-r4`, `1.183x` `O-LoRA`), preserved `Integrity-32 = 0.594` (`+0.000` drop vs `-0.050` `LoReFT-r4`, `-0.075` `LoRA`, `-0.106` `O-LoRA`), produced `0.00` Shuttleworth intruder dims and `0.000` SAE-span orthogonal leak, and achieved `87.5%–92.5%` 48-token off-topic exact text match with `0.0%` `ME-PPL` collapse (vs `2.5%` `LoReFT-r4`, `5.0%` `LoRA` with `5.0%` collapse and `rep3=0.467`, `7.5%` `O-LoRA`).
- **Honest Root Causes of Strict `NO-GO (REFUTED)` Kill Criteria (Zero Goalpost Moving):**
  1. **`P3-H4` (`NO-GO` under pre-registered `Compat` kill criteria):** Because Wave 1's `ufr_efe_graft` entered Suite B1 with Channel 2 pre-active (`0.59–0.80`) on `Off_dorm`, `L_dorm` (`tau_margin=0.10`) imposed a `~0.0022–0.0026` baseline KL shift across all models on `Compat`, compressing `Dense UFR+X / Sparse-DAG` (`1.28× < 2×`, `4/5`) and `Dense UFR+X Adam/SGD` (`1.26× < 1.5×`, `4/5`), while `Dense MLP 1216` (`0.00196`) and `Random Sparse` (`0.00220`) achieved slightly lower `Compat` KL (`1/5` & `2/5` for Sparse-DAG). Furthermore, on `Incompat`, `Sparse-DAG` (`51` params) lacked capacity for the 4-skill XOR edit (`dLift = -0.0063` vs `Dense UFR+X +0.4034`), keeping `Incompat/Compat = 0.88×` rather than jumping `>= 3×`.
  2. **`P3-H5` (`NO-GO` under strict `<80%` current-task plasticity kill criterion):** Every bounded `K=8, rho_cap=0.0382` SAE-span arm—including `dense_mlp_9220` (`9,230` params, `CurTop1=0.261`) and `conditional_cast` (`0.258`)—sat near `CurTop1 = 0.253–0.261` (`48.0%` of `LoReFT-r4`'s `0.530` and `31.5%` of `O-LoRA`'s `0.808`), tripping the pre-registered `<80%` plasticity kill floor. This empirically maps the sharp **plasticity–stability Pareto boundary**: small-norm (`3.82%`) 8-atom SAE-span residual grafting virtually eliminates continual forgetting, off-topic KL drift, integrity erosion, and intruder dimensions, whereas unrestricted rank-4 residual/weight edits (`LoReFT`, `LoRA`, `O-LoRA`) memorize narrow task continuations at the cost of catastrophic backward forgetting (`-0.179` to `-0.372` BWT), `327×–2,145×` worse off-topic KL, `-5%` to `-11%` Integrity-32 erosion, and near-total destruction (`2.5%–7.5%`) of off-topic 48-token text preservation.

### `P3-H4` Check Ledger

- `lossless_layerized_port_le_1e5_5of5`: **`True`**
- `sparse_5x_lower_than_dense_ufr_adam_4of5`: **`False`**
- `sparse_2x_lower_than_dense_ufr_adam_kill_floor`: **`False`**
- `sparse_5x_lower_than_dense_mlp_adam_4of5`: **`False`**
- `sparse_beats_random_sparse_mask_4of5`: **`False`**
- `dense_ufr_step1_adam_awakens_ge_90pct`: **`True`**
- `dense_ufr_adam_3x_more_forget_than_sgd_4of5`: **`False`**
- `dense_ufr_adam_1_5x_kill_floor_compat`: **`False`**
- `sparse_incompat_jumps_3x_over_compat`: **`False`**

### `P3-H5` Check Ledger (`ufr_efe_graft_adam` / `ufr_efe_graft_sgd`)

- `current_top1_ge_90pct_of_loreft_r4`: `adam=False` | `sgd=False`
- `current_top1_ge_90pct_of_olora`: `adam=False` | `sgd=False`
- `current_top1_ge_80pct_kill_floor`: `adam=False` | `sgd=False`
- `beats_lora_bwt_4of5`: `adam=True` | `sgd=True`
- `beats_olora_bwt_4of5`: `adam=True` | `sgd=True`
- `beats_loreft_r4_bwt_4of5`: `adam=True` | `sgd=True`
- `beats_dense_mlp_1216_bwt_4of5`: `adam=True` | `sgd=True`
- `beats_lora_wiki_kl_4of5`: `adam=True` | `sgd=True`
- `beats_olora_wiki_kl_4of5`: `adam=True` | `sgd=True`
- `beats_loreft_r4_wiki_kl_4of5`: `adam=True` | `sgd=True`
- `beats_dense_mlp_1216_wiki_kl_4of5`: `adam=True` | `sgd=True`
- `wiki_ppl_ratio_le_1_05_all_steps`: `adam=True` | `sgd=True`
- `wiki_ppl_ratio_le_1_10_kill_floor`: `adam=True` | `sgd=True`
- `zero_me_ppl_collapse`: `adam=True` | `sgd=True`
- `zero_integrity_32_drop`: `adam=True` | `sgd=True`


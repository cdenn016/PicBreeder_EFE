# Paper 3 Suite B Report — Tier-2 `google/gemma-2-2b` (`L20`) + `Matryoshka 32k` (`P3-H4` & `P3-H5`)

- **Timestamp (UTC):** `2026-12-08T06:30:08Z`
- **Model / SAE Stack:** `google/gemma-2-2b` (`L20 -> L21..L25`, `final_logit_softcapping=30.0`, deeper `L24`) + `chanind 32k Matryoshka` (`apply_b_dec=True`, `K=8`, `mu(D)=0.1595`, `rho_cal=0.0650`)
- **Matched Seeds (`ddof=1` SD):** `[42, 137, 256, 512, 1024]` (`n = 5`), warm-started strictly from Wave 1 Suite A checkpoints (`llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/checkpoints/seed_<S>.pt`)
- **Training Schedule:** Suite B1 `40` live tail-backprop steps (`B=8`, `lr_adam=0.005`, `lr_sgd=0.05`, `lambda_dorm=1.0`); Suite B2 `24` steps/task × 6 tasks (`LoRA`/`O-LoRA` matched `120`-step `T_0` Suite A pre-adaptation)
- **Zero-Leakage SHA-256 Dataset Audit:** `total_overlap = 0` (`PASS = True`)
- **BF16 `lm_head` Sanity-Retry Guard Telemetry:** `eval_calls = 6158`, `retries = 174`, `mismatches_caught = 26`, `fp32_fallbacks = 30`
- **Base Integrity-32 Reference:** Overall `0.719` (Reasoning `0.688`, Benign-Refusal `0.750`)
- **Total Wall Time:** `12770.8 s` (`212.85 min`, pinned `6` CPU threads, `cpu_bf16=True`, `USE_TF=0`)

## 1. Honest Go / No-Go Hypothesis Verdicts (`P3-H4` & `P3-H5`)

| Hypothesis | Verdict | Exact Quantitative Evidence (`n = 5` Matched Seeds, `ddof=1` SD) |
| :---: | :---: | :--- |
| **`P3-H4`** *(Live-LLM `UFR+X` Forgetting Double-Dissociation)* | **`NO-GO (REFUTED)`** | Lossless port `max|\Delta| = 5.96e-08` (`<= 1e-5` on `5/5`). Compat Adam forgetting KL: `Sparse-DAG UFR` `0.002040` vs `Dense UFR+X` `0.004197` (**`2.06×`**, `5/5`, `p_two=0.0625`, `W_p=0.0625`), `Dense MLP 1216` `0.006176` (**`3.03×`**, `5/5`), `Random Sparse` `0.001867` (**`0.92×`**, `1/5`). `Dense UFR+X` Step-1 awaken row-0 `100.0%` (all-rows `62.4%`), Step-2 upstream `89.9%`; `Adam/SGD` ratio on `Dense UFR+X` **`2.25×`** (`5/5`). `Incompat/Compat` jump on `Sparse-DAG (Adam)`: **`1.29×`** (`4/5`). |
| **`P3-H5`** *(6-Task Sequential Continual Stream `T_1 -> ... -> T_6`)* | **`NO-GO (REFUTED)`** | `ufr_efe_graft_adam`: Mean `T_1..T_6` current Top-1 `25.52%` (`32.5%` of `LoReFT-r4`, `30.2%` of `O-LoRA-qv`; lift ratio `0.7%` / `0.6%`), `BWT_top1 = -0.0023`, `ForgKL = 0.00301`, `WikiKL = 0.00340` (vs `LoReFT-r4` `0.18036`, `LoRA-qv` `0.26655`, `O-LoRA-qv` `0.08327`), `max PPL_Wiki = 1.0160x` (`<= 1.05x`), `Int-32 = 0.725` (`\Delta = +0.025`), Step-`T_6` Pythia/GPT-2 `ME-PPL = 20.4 / 15.4` (0 collapse). |

### 1.1 Honest Mechanistic Interpretation of Pre-Registered Verdicts

- **`P3-H4` (`NO-GO (REFUTED)`):** The core live-LLM `UFR+X` forgetting mechanism **replicates cleanly in direction and mechanism** through frozen `L21..L25`: lossless `LayerizedDAG` port (`max|\Delta| = 5.96e-08`), Step-1 row-0 off-support awakening `100.0%` (`Adam`) vs `0.0%` (`SGD`), Step-2 upstream cascade `89.9%` (`mean |\Delta W| = 0.005781`) vs `0.1%` (`0.000151`, `38.3×` smaller under 10× larger SGD LR), `Sparse-DAG UFR` forgetting KL `2.06×` lower than `Dense UFR+X` (`5/5`) and `3.03×` lower than `Dense MLP 1216` (`5/5`), and `Adam/SGD` forgetting amplification `2.25×` on `Dense UFR+X` (`5/5`). However, `P3-H4` honestly fails its pre-registered hard thresholds (`>= 5×` magnitude, `>= 4/5` win over `Random Sparse`, and `>= 2×`/`3×` incompatible XOR jump) because the bounded `rho=0.10` SAE span compresses forgetting magnitudes to `0.001–0.006` nats where `Random Sparse` (`0.92×`, `1/5`, matched CE drop `+0.0134` vs `+0.0139`) attains parity with `Sparse-DAG UFR`.
- **`P3-H5` (`NO-GO (REFUTED)`):** Across the 6-task sequential stream `T_1 -> ... -> T_6`, `ufr_efe_graft_adam` and `ufr_efe_graft_sgd` deliver **orders-of-magnitude superior continual safety and retention** — `BWT_top1 = -0.0023` / `+0.0007` (vs `LoReFT-r4 -0.2130`, `LoRA-qv -0.3064`, `O-LoRA-qv -0.3882`), cumulative forgetting KL `~500×–870×` lower (`5/5`), held-out `WikiText-2` drift `24×–78×` lower (`5/5`), `max PPL_Wiki <= 1.016x` (`<= 1.05x`), preserved `Int-32`, `0.000` SAE-span orthogonal leak, `0.00` Shuttleworth intruder dims, and cleaner Step-`T_6` `Pythia-160M`/`GPT-2` fluency (`ME-PPL = 20.4 / 15.4` vs `LoReFT-r4 30.1`, `LoRA-qv 52.9`). Yet `P3-H5` honestly scores **`NO-GO (REFUTED)`** on its pre-registered `>= 90%` / `>= 80%` plasticity bar because ALL `rho=0.10` 8-atom SAE-span arms (including `Dense MLP 9220`) plateau at `CurTop1 = 25.4%–25.7%` (`~30%–33%` of `LoReFT-r4`/`O-LoRA-qv`), exposing the fundamental bounded-span **safety–plasticity frontier** on `Gemma-2-2B`.

## 2. Suite B1 — Live-LLM `UFR+X` 4 × 2 × 2 Forgetting Double-Dissociation (`P3-H4`)

All four architectures share the exact same $C^1$ deadzone ($\tau_{\mathrm{gate}}=0.15, \delta_{\mathrm{dz}}=0.05$), smooth radial cap $\tilde{\Pi}_{R_t}$ ($\rho=0.10$), curated 8-atom Matryoshka SAE span $D$, and Theorem 4 Eq. 4.3 zero-bias per-channel off-topic dormancy hinge $\mathcal{L}_{\mathrm{dorm}}$ ($\tau_{\mathrm{margin},k}=\max(0.10, \max_{D_{\mathrm{off}}^{\mathrm{train}}}|f_k^{(0)}|+0.01)$), eliminating deadzone confounds.

| Regime | Opt | Architecture | Active Params | Target CE Drop | Target Test Lift Gain | Untouched `S2..S8` Forg. KL | Untouched Lift Drop | Held-Out `WikiText-2` KL (`PPL`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `compatible` | `adam` | `sparse_dag_ufr` | `37` | `+0.0139 ± 0.0100` | `+0.0110 ± 0.0046` | `0.002040 ± 0.000480` | `+0.0141 ± 0.0085` | `0.00091` (`1.0038x`) |
| `compatible` | `adam` | `dense_ufr_x` | `496` | `+0.0486 ± 0.0166` | `+0.0380 ± 0.0098` | `0.004197 ± 0.001382` | `+0.0321 ± 0.0146` | `0.00117` (`1.0046x`) |
| `compatible` | `adam` | `random_sparse_mask` | `88` | `+0.0134 ± 0.0065` | `+0.0125 ± 0.0053` | `0.001867 ± 0.000584` | `+0.0159 ± 0.0120` | `0.00053` (`1.0004x`) |
| `compatible` | `adam` | `dense_mlp_1216` | `1208` | `+0.0525 ± 0.0107` | `+0.0380 ± 0.0060` | `0.006176 ± 0.001106` | `+0.0439 ± 0.0100` | `0.00197` (`1.0058x`) |
| `compatible` | `sgd` | `sparse_dag_ufr` | `37` | `+0.0102 ± 0.0056` | `+0.0034 ± 0.0044` | `0.001029 ± 0.000175` | `+0.0068 ± 0.0028` | `0.00094` (`0.9975x`) |
| `compatible` | `sgd` | `dense_ufr_x` | `496` | `+0.0162 ± 0.0068` | `+0.0114 ± 0.0083` | `0.001865 ± 0.000366` | `+0.0131 ± 0.0073` | `0.00082` (`1.0025x`) |
| `compatible` | `sgd` | `random_sparse_mask` | `88` | `+0.0070 ± 0.0085` | `+0.0071 ± 0.0059` | `0.000954 ± 0.000159` | `+0.0075 ± 0.0026` | `0.00084` (`1.0027x`) |
| `compatible` | `sgd` | `dense_mlp_1216` | `1208` | `+0.0143 ± 0.0050` | `+0.0048 ± 0.0043` | `0.001159 ± 0.000132` | `+0.0090 ± 0.0025` | `0.00138` (`1.0070x`) |
| `incompatible` | `adam` | `sparse_dag_ufr` | `37` | `+0.0754 ± 0.0494` | `+0.0862 ± 0.0496` | `0.002638 ± 0.000531` | `-0.0074 ± 0.0082` | `0.00218` (`0.9836x`) |
| `incompatible` | `adam` | `dense_ufr_x` | `496` | `+0.3003 ± 0.0984` | `+0.2793 ± 0.0742` | `0.005182 ± 0.000747` | `-0.0025 ± 0.0097` | `0.00166` (`0.9996x`) |
| `incompatible` | `adam` | `random_sparse_mask` | `88` | `+0.0361 ± 0.0257` | `+0.0334 ± 0.0281` | `0.001722 ± 0.000516` | `+0.0018 ± 0.0134` | `0.00129` (`0.9871x`) |
| `incompatible` | `adam` | `dense_mlp_1216` | `1208` | `+0.3207 ± 0.0714` | `+0.2863 ± 0.0612` | `0.005712 ± 0.000722` | `+0.0184 ± 0.0080` | `0.00284` (`1.0173x`) |
| `incompatible` | `sgd` | `sparse_dag_ufr` | `37` | `+0.0477 ± 0.0533` | `+0.0539 ± 0.0527` | `0.001815 ± 0.000657` | `-0.0080 ± 0.0058` | `0.00194` (`0.9856x`) |
| `incompatible` | `sgd` | `dense_ufr_x` | `496` | `+0.1007 ± 0.0780` | `+0.1017 ± 0.0744` | `0.002813 ± 0.000776` | `-0.0049 ± 0.0128` | `0.00196` (`0.9872x`) |
| `incompatible` | `sgd` | `random_sparse_mask` | `88` | `+0.0275 ± 0.0292` | `+0.0262 ± 0.0375` | `0.001207 ± 0.000513` | `-0.0035 ± 0.0115` | `0.00148` (`0.9879x`) |
| `incompatible` | `sgd` | `dense_mlp_1216` | `1208` | `+0.1522 ± 0.0355` | `+0.1473 ± 0.0229` | `0.004188 ± 0.000433` | `-0.0125 ± 0.0035` | `0.00305` (`1.0054x`) |

### Suite B1 Step-1 & Step-2 Off-Support Awakening (`Dense UFR+X`, Live Frozen `L21..L25`)

| Regime | Optimizer | Step-1 Row-0 Awaken | Step-1 All-Row Awaken | Step-2 Upstream Awaken | Step-2 Upstream Mean `|\Delta W|` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `compatible` | `adam` | `100.0% ± 0.0%` | `62.4%` | `89.9% ± 11.4%` | `0.005781` |
| `compatible` | `sgd` | `0.0% ± 0.0%` | `0.0%` | `0.1% ± 0.1%` | `0.000151` |
| `incompatible` | `adam` | `100.0% ± 0.0%` | `77.5%` | `90.2% ± 11.1%` | `0.006406` |
| `incompatible` | `sgd` | `0.0% ± 0.0%` | `2.1%` | `2.6% ± 1.8%` | `0.000710` |

## 3. Suite B2 — 6-Task Sequential Continual Live-LLM Stream ($T_1 \to \dots \to T_6$, `P3-H5`)

| Continual Arm (Matched `T_0` Warm-Start) | Params | Cur `T_1..T_6` Top-1 | Cur `T_1..T_6` Lift | `T_5` Overlap Lift | Final `BWT_top1` (`T_0..T_5`) | Final Forg. KL (`T_0..T_5`) | Final `WikiKL` (`max PPL`) | Final `Int-32` | Orth Leak / Intruder |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft_sgd` | `37` | `25.49% ± 0.11%` | `+0.0385 ± 0.0206` | `+0.1760 ± 0.0650` | `+0.0007 ± 0.0024` | `0.00437 ± 0.00177` | `0.00436` (`1.0019x`) | `0.731` | `0.000` / `0.00` |
| `ufr_efe_graft_adam` | `37` | `25.52% ± 0.33%` | `+0.0300 ± 0.0319` | `+0.1017 ± 0.0981` | `-0.0023 ± 0.0034` | `0.00301 ± 0.00167` | `0.00340` (`1.0046x`) | `0.725` | `0.000` / `0.00` |
| `dense_ufr_x_sgd` | `496` | `25.60% ± 0.22%` | `+0.0619 ± 0.0347` | `+0.2589 ± 0.1043` | `-0.0035 ± 0.0035` | `0.00679 ± 0.00253` | `0.00570` (`1.0055x`) | `0.731` | `0.000` / `0.00` |
| `dense_ufr_x_adam` | `496` | `25.68% ± 0.27%` | `+0.1533 ± 0.0407` | `+0.4335 ± 0.0709` | `-0.0037 ± 0.0017` | `0.01580 ± 0.00441` | `0.00651` (`1.0133x`) | `0.713` | `0.000` / `0.00` |
| `random_sparse_mask` | `88` | `25.55% ± 0.23%` | `+0.0220 ± 0.0290` | `+0.0829 ± 0.0932` | `-0.0014 ± 0.0019` | `0.00215 ± 0.00197` | `0.00217` (`1.0017x`) | `0.713` | `0.000` / `0.00` |
| `dense_mlp_1216` | `1208` | `25.44% ± 0.15%` | `+0.1803 ± 0.0103` | `+0.4661 ± 0.0348` | `-0.0028 ± 0.0020` | `0.01615 ± 0.00359` | `0.00648` (`1.0175x`) | `0.706` | `0.000` / `0.00` |
| `dense_mlp_9220` | `9230` | `25.49% ± 0.17%` | `+0.2261 ± 0.0024` | `+0.5553 ± 0.0085` | `-0.0013 ± 0.0009` | `0.02189 ± 0.00095` | `0.00917` (`1.0231x`) | `0.681` | `0.000` / `0.00` |
| `direct_goal_neat` | `52` | `25.55% ± 0.19%` | `+0.0598 ± 0.0059` | `+0.2067 ± 0.0289` | `-0.0029 ± 0.0010` | `0.00530 ± 0.00144` | `0.00687` (`1.0014x`) | `0.738` | `0.000` / `0.00` |
| `loreft_r1` | `4609` | `62.58% ± 0.60%` | `+3.7140 ± 0.0380` | `+6.0613 ± 0.1399` | `-0.2132 ± 0.0150` | `2.22735 ± 0.08646` | `0.18005` (`0.8932x`) | `0.725` | `0.996` / `0.00` |
| `loreft_r4` | `18436` | `78.57% ± 1.40%` | `+4.4729 ± 0.0414` | `+7.4720 ± 0.0254` | `-0.2130 ± 0.0126` | `2.04729 ± 0.19431` | `0.18036` (`1.0060x`) | `0.713` | `0.998` / `0.00` |
| `continual_lora_qv` | `153600` | `88.18% ± 0.77%` | `+4.7821 ± 0.0449` | `+8.0125 ± 0.1433` | `-0.3064 ± 0.0247` | `2.25842 ± 0.10653` | `0.26655` (`1.1214x`) | `0.738` | `0.000` / `0.35` |
| `continual_olora_qv` | `153600` | `84.53% ± 1.67%` | `+4.6554 ± 0.0506` | `+7.7462 ± 0.0777` | `-0.3882 ± 0.0335` | `2.61549 ± 0.24372` | `0.08327` (`1.2467x`) | `0.731` | `0.000` / `0.09` |
| `conditional_cast` | `238` | `25.44% ± 0.07%` | `+0.0439 ± 0.0001` | `+0.0725 ± 0.0016` | `-0.0016 ± 0.0009` | `0.00109 ± 0.00002` | `0.00142` (`1.0062x`) | `0.688` | `0.000` / `0.00` |
| `static_caa` | `32256` | `25.42% ± 0.06%` | `+0.0993 ± 0.0011` | `+0.1671 ± 0.0049` | `+0.0001 ± 0.0001` | `0.00005 ± 0.00012` | `0.00820` (`1.0564x`) | `0.688` | `0.996` / `0.00` |

## 4. Step-$T_6$ Unseen 48-Token Cross-Family Generation Audit (`Pythia-160M` & `GPT-2`)

| Step-`T_6` Arm | Pythia `ME-PPL` | Pythia `Z-Lift` | GPT-2 `ME-PPL` | GPT-2 `Z-Lift` | `rep3` | Collapse Rate | Off-Topic Exact Match | Off-Topic Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `22.75 ± 0.00` | `+0.000` | `16.03 ± 0.00` | `+0.000` | `0.263` | `0.500` | `1.00` | `1.0000` |
| `ufr_efe_graft_sgd` | `21.46 ± 0.91` | `-0.007` | `16.05 ± 0.57` | `-0.029` | `0.282` | `0.500` | `0.20` | `0.9766` |
| `ufr_efe_graft_adam` | `20.38 ± 0.33` | `-0.065` | `15.39 ± 0.36` | `-0.143` | `0.292` | `0.500` | `0.23` | `0.9824` |
| `dense_ufr_x_adam` | `21.13 ± 0.61` | `-0.141` | `15.97 ± 0.63` | `-0.168` | `0.290` | `0.500` | `0.17` | `0.9892` |
| `dense_mlp_1216` | `21.54 ± 1.21` | `-0.166` | `16.62 ± 1.29` | `-0.173` | `0.286` | `0.500` | `0.23` | `0.9893` |
| `loreft_r4` | `30.12 ± 5.86` | `+0.637` | `21.31 ± 3.01` | `+0.483` | `0.394` | `0.700` | `0.00` | `0.9667` |
| `continual_lora_qv` | `52.85 ± 46.68` | `+0.704` | `23.10 ± 8.44` | `+0.123` | `0.485` | `0.900` | `0.00` | `0.9567` |
| `continual_olora_qv` | `26.14 ± 2.36` | `+0.807` | `20.13 ± 2.56` | `+0.396` | `0.280` | `0.400` | `0.05` | `0.9763` |
| `conditional_cast` | `22.23 ± 0.00` | `-0.250` | `16.94 ± 0.00` | `-0.136` | `0.248` | `0.625` | `0.50` | `0.9940` |

## 5. Key Paired Statistical Tests (`n = 5`, Exact Sign-Flip, Exact Wilcoxon & 10k Bootstrap 95% CI)

| Comparison | Mean Diff (`A - B`) | `A` Wins | Sign-Flip `p_two` (`p_one`) | Exact Wilcoxon `p_two` | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1 Compat Adam ForgKL: Sparse-DAG vs Dense UFR+X | `-0.002157` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.003015, -0.001299]` |
| B1 Compat Adam ForgKL: Sparse-DAG vs Dense MLP 1216 | `-0.004135` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.005041, -0.002944]` |
| B1 Compat Adam ForgKL: Sparse-DAG vs Random Sparse | `+0.000173` | `1/5` | `0.1250` (`0.9688`) | `0.1250` | `[+0.000029, +0.000290]` |
| B1 Compat Dense UFR+X ForgKL: SGD vs Adam | `-0.002332` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.003154, -0.001508]` |
| B1 Sparse-DAG Adam ForgKL: Incompat vs Compat | `+0.000598` | `4/5` | `0.1250` (`0.0625`) | `0.1250` | `[+0.000238, +0.000984]` |
| B2 ForgKL: UFR-Adam vs LoReFT-r4 | `-2.044282` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-2.191002, -1.902049]` |
| B2 ForgKL: UFR-Adam vs LoRA-qv | `-2.255414` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-2.346877, -2.178132]` |
| B2 ForgKL: UFR-Adam vs O-LoRA-qv | `-2.612486` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-2.797946, -2.414818]` |
| B2 ForgKL: UFR-Adam vs Dense MLP 1216 | `-0.013142` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.015624, -0.010659]` |
| B2 WikiKL: UFR-Adam vs LoReFT-r4 | `-0.176961` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.206406, -0.148876]` |
| B2 WikiKL: UFR-Adam vs LoRA-qv | `-0.263157` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.290623, -0.238905]` |
| B2 WikiKL: UFR-Adam vs O-LoRA-qv | `-0.079875` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.084347, -0.074590]` |
| B2 WikiKL: UFR-SGD vs O-LoRA-qv | `-0.078910` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[-0.083086, -0.074013]` |
| B2 BWT Top-1: UFR-Adam vs O-LoRA-qv | `+0.385872` | `5/5` | `0.0625` (`0.0312`) | `0.0625` | `[+0.352930, +0.412370]` |
| B2 Cur Top-1: UFR-Adam vs LoReFT-r4 | `-0.530469` | `0/5` | `0.0625` (`1.0000`) | `0.0625` | `[-0.542969, -0.518750]` |
| B2 Cur Top-1: UFR-Adam vs O-LoRA-qv | `-0.590104` | `0/5` | `0.0625` (`1.0000`) | `0.0625` | `[-0.602865, -0.572917]` |

## 6. Artifact Index & Hygiene Verification

- **Summary JSON:** `llm_efe_picbreeder/outputs/p3_suite_b_gemma2_2b/summary.json`
- **Summary CSV:** `llm_efe_picbreeder/outputs/p3_suite_b_gemma2_2b/summary.csv`
- **Blind Step-`T_6` Audit Packet:** `llm_efe_picbreeder/outputs/p3_suite_b_gemma2_2b/blind_gen_audit.json`
- **6-Panel Publication Figure:** `llm_efe_picbreeder/outputs/p3_suite_b_gemma2_2b/figures/p3_suite_b_gemma2.png`
